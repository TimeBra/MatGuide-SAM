from typing import Dict, Optional

import torch
from torch.nn import functional as F


def _as_mask_tensor(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    mask = mask.float()
    if mask.shape[-2:] != size:
        mask = F.interpolate(mask, size=size, mode="nearest")
    return (mask > 0.5).float()


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, probs.dim()))
    intersection = (probs * target).sum(dim=dims)
    denominator = probs.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def _gradient_magnitude(mask: torch.Tensor) -> torch.Tensor:
    grad_x = F.pad((mask[..., :, 1:] - mask[..., :, :-1]).abs(), (0, 1, 0, 0))
    grad_y = F.pad((mask[..., 1:, :] - mask[..., :-1, :]).abs(), (0, 0, 0, 1))
    return grad_x + grad_y


def soft_boundary_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    pred_boundary = _gradient_magnitude(probs)
    target_boundary = _gradient_magnitude(target)
    return F.l1_loss(pred_boundary, target_boundary)
