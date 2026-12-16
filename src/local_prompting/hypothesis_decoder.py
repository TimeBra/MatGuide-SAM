"""Spatial competition between semantic predictions and query appearance."""
import torch
from torch import nn
from torch.nn import functional as F


def local_mean(x, size):
    # Separable box filter, with no zero contribution from padding.
    x = F.avg_pool2d(x, (1, size), 1, (0, size//2), count_include_pad=False)
    return F.avg_pool2d(x, (size, 1), 1, (size//2, 0), count_include_pad=False)


def evidence(gray, probabilities):
    if gray.ndim != 4 or gray.size(1) != 1 or probabilities.shape != (len(gray), 2, *gray.shape[-2:]):
        raise ValueError('Expected aligned Bx1xHxW images and Bx2xHxW probabilities')
    axes = (-2, -1)
    centered = gray - gray.mean(axes, keepdim=True)
    z = centered / (centered.square().mean(axes, keepdim=True) + 1e-5).sqrt()
    p = probabilities.float()
    logits = torch.logit(p, eps=1e-5).clamp(-8, 8)
    correlation = (z * p).mean(axes, keepdim=True)
    polarity = (8 * correlation.sum(1, keepdim=True)).tanh()
    local = z - local_mean(z, 21)
    density = p.mean(axes, keepdim=True).expand_as(p)
    # Both polarities occur. Preserve raw contrast as well as phase-oriented evidence.
    return torch.cat([logits / 4, p * 2 - 1, density, z, local, z * polarity,
                      local * polarity, (z - local_mean(z, 3)).abs(),
                      correlation.expand_as(p) * 3], 1).clamp(-4, 4)


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.SiLU())


def correction_strength(x):
    # Measure the risk on the complete image, never on individual tiles.
    axes = (-2, -1)
    uncertain = (x[:, :1].abs() < .5).float().mean(axes, keepdim=True)
    disagree = (x[:, :1] * x[:, 1:2] < 0).float().mean(axes, keepdim=True)
    occupancy = (x[:, :1] > 0).float().mean(axes, keepdim=True)
    risk = torch.maximum(torch.maximum(uncertain / 4, disagree), occupancy - .85)
    return ((risk - .02) / .05).clamp(0, 1)


class HypothesisDecoder(nn.Module):
    """Compete full-resolution hypotheses after merging overlapping tiles."""
    def __init__(self, mode='mixed'):
        super().__init__()
        self.mode = mode
        self.fine = block(13, 12)
        self.mid = block(12, 24)
        self.coarse = block(24, 32)
        self.merge = block(56, 24)
        self.readout = nn.Sequential(block(36, 16), nn.Conv2d(16, 4, 1))
        nn.init.zeros_(self.readout[-1].weight)
        with torch.no_grad():
            self.readout[-1].bias.copy_(torch.tensor([2., 0., 0., 0.]))

    def decode(self, x):
        def up(feature, skip):
            return torch.cat([F.interpolate(feature, skip.shape[-2:], mode='bilinear', align_corners=False), skip], 1)

        fine = self.fine(x)
        mid = self.mid(F.avg_pool2d(fine, 2, ceil_mode=True))
        coarse = self.coarse(F.avg_pool2d(mid, 4, ceil_mode=True))
        merged = self.merge(up(coarse, mid))
        output = self.readout(up(merged, fine))
        weights = output[:, :3].softmax(1)
        appearance = 8 * torch.tanh(output[:, 3:] / 4)
        logits = (weights * torch.cat([4*x[:, :2], appearance], 1)).sum(1, keepdim=True)
        return logits, weights

    def predict_evidence(self, x):
        logits, _ = self.decode(x)
        if self.mode in ('guarded', 'single'):
            logits = torch.lerp(4*x[:, :1], logits, correction_strength(x))
        return logits

    def forward(self, gray, probabilities, enabled=True):
        if not enabled:
            return probabilities[:, :1]
        if self.mode == 'single':
            probabilities = probabilities[:, :1].expand(-1, 2, -1, -1)
        return self.predict_evidence(evidence(gray, probabilities)).sigmoid()


def hypothesis_loss(logits, target):
    prob = logits.sigmoid()
    intersection = (prob * target).sum((1, 2, 3))
    union = (prob + target).sum((1, 2, 3)) - intersection
    jaccard = 1 - (intersection + 1) / (union + 1)
    return jaccard.mean() + .2 * F.binary_cross_entropy_with_logits(logits, target)


def morphology_features(x):
    z = x[:, 6:7]
    histogram = [(z > threshold).float() for threshold in (-1.5,-1.,-.5,0.,.5,1.,1.5)]
    # Standardized intensities, predicted occupancy and intensity-mask covariance.
    return torch.cat([*histogram, x[:,4:6], x[:,11:13]], 1).mean((-2,-1))


class MorphologyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.general = HypothesisDecoder('guarded')
        self.interface = HypothesisDecoder()
        self.selector = nn.Linear(11,1)
        self.register_buffer('mu', torch.zeros(11))
        self.register_buffer('std', torch.ones(11))

    def routing(self, x):
        f = (morphology_features(x)-self.mu)/self.std
        return self.selector(f).sigmoid()[:, :, None, None]

    def predict_evidence(self, x):
        return torch.lerp(self.general.predict_evidence(x), self.interface.predict_evidence(x),
                          self.routing(x))

    def forward(self, gray, probabilities, enabled=True):
        if not enabled:
            return probabilities[:, :1]
        return self.predict_evidence(evidence(gray, probabilities)).sigmoid()
