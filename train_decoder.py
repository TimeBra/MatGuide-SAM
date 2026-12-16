"""Fit the two heads and selector from frozen SAM predictions on source data."""
import copy
import random

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm

from predict import PromptPredictor, rgb
from src.cache import set_seed
from src.local_prompting.hypothesis_decoder import (HypothesisDecoder, MorphologyDecoder,
    evidence, hypothesis_loss, morphology_features)
from src.simulate import simulate, simulate_interfaces


def prepare(args, split):
    predictor = PromptPredictor(args.sam, args.weights, args.device)
    paths = {path.name: path for path in predictor.pairs}
    train = {row['image'] for row in split['train']}
    supports = [i for i, p in enumerate(predictor.pairs) if p.name in train]
    if len(supports) != 43 or train.intersection(row['image'] for row in split['validation']):
        raise ValueError('Check the source split and support files')

    def pack(gray, probabilities, mask):
        g = torch.as_tensor(gray, device=args.device).float()[None, None] / 255
        x = evidence(g, torch.as_tensor(probabilities, device=args.device)[None])
        y = torch.as_tensor(mask, device=args.device)[None, None].float()
        return torch.cat([x, y], 1).half().cpu()

    def real(group):
        result = []
        for row in tqdm(split[group], desc=group):
            path = paths[row['image']]
            indices = [i for i in supports if predictor.pairs[i] != path]
            maps = predictor.probability_maps(rgb(path), indices)
            with Image.open(path) as img, Image.open(path.parent.parent/'masks'/path.name) as mask:
                result.append(pack(np.array(img.convert('L')), maps, np.array(mask.convert('L')) > 127))
        return result

    def simulated(offset, count):
        result = []
        for i in tqdm(range(count), desc=f'Simulated fields {offset}'):
            gray, gt = simulate_interfaces(offset+i) if offset >= 30000 else simulate(offset+i, i%2 == 0)
            maps = predictor.probability_maps(np.repeat(gray[..., None], 3, axis=-1), supports)
            result.append(pack(gray, maps, gt))
        return result

    return (real('train'), real('validation'), simulated(10000, 160), simulated(20000, 40),
            simulated(30000, 160), simulated(40000, 40))


@torch.no_grad()
def validate(model, examples, device, per_image=False, raw=False):
    scores = []
    for row in examples:
        x = row.to(device).float()
        target = x[:, -1:].bool()
        if model is None:
            pred = x[:, :1] > 0
        elif raw:
            pred = model.decode(x[:, :-1])[0] > 0
        else:
            pred = model.predict_evidence(x[:, :-1]) > 0
        scores.append((pred & target).sum() / (pred | target).sum().clamp_min(1))
    values = torch.stack(scores)
    return values.tolist() if per_image else float(values.mean())


def crops(items, device, size=192):
    batch = []
    for row in items:
        y, x = [random.randint(0, d-size) for d in row.shape[-2:]]
        tile = row[..., y:y+size, x:x+size]
        batch.append(tile)
    batch = torch.cat(batch).to(device).float()
    if random.random() < .5:
        batch = batch.flip(-1)
    return torch.rot90(batch, random.randrange(4), (-2, -1))


def fit_selector(model, positive, negative):
    x = torch.cat([morphology_features(row[:, :-1].float()) for row in positive+negative])
    y = (torch.arange(len(x)) < len(positive)).float()[:,None]
    model.mu.copy_(x.mean(0))
    model.std.copy_(x.std(0).clamp_min(.01))
    features = (x-model.mu) / model.std
    optimizer = torch.optim.LBFGS(model.selector.parameters(), max_iter=80, line_search_fn='strong_wolfe')
    def objective():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model.selector(features),y)
        loss = loss + .002*model.selector.weight.square().sum()
        loss.backward()
        return loss
    optimizer.step(objective)
    model.selector.requires_grad_(False)


def fit_head(model, train, validation, device, epochs, real=None):
    general = real is not None
    head = model if general else model.interface
    floor = validate(None if general else model.general, validation[0], device) - .005
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0001)
    best, selected = -1, None

    def batches():
        if general:
            order = random.sample(train, len(train))
            for i in range(0, len(order), 4):
                yield random.sample(real, 4) + order[i:i+4]
        else:
            for _ in range(2):
                order = np.random.permutation(len(train))
                for i in range(0, len(order), 8):
                    yield [train[k] for k in order[i:i+8]]

    for epoch in range(1, epochs+1):
        head.train()
        for rows in batches():
            batch = crops(rows, device)
            x, y = batch[:, :-1], batch[:, -1:]
            optimizer.zero_grad(set_to_none=True)
            logits = head.decode(x)[0]
            loss = hypothesis_loss(logits, y)
            if not general:
                loss = loss + .35 * hypothesis_loss(-logits, 1-y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        model.eval()
        scores = [validate(model, group, device) for group in validation]
        if general:
            scores[0] = np.mean(validate(model, validation[0], device, per_image=True))
        print('General' if general else 'Interface', epoch, scores, flush=True)
        if scores[0] >= floor and np.mean(scores) > best:
            best, selected = np.mean(scores), copy.deepcopy(head.state_dict())
    if selected is None:
        raise RuntimeError('No epoch met the validation constraint')
    head.load_state_dict(selected)


def fit_decoder(args, split):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    real, valid, sim, sim_valid, interfaces, int_valid = prepare(args, split)
    epochs = args.epochs or 30
    set_seed(42)
    general = HypothesisDecoder('guarded').to(args.device)
    fit_head(general, sim, [valid, sim_valid], args.device, epochs, real)
    set_seed(42)
    model = MorphologyDecoder()
    model.general.load_state_dict(general.state_dict())
    model.general.requires_grad_(False)
    fit_selector(model, interfaces, real + sim[1::2])
    model.to(args.device).eval()
    fit_head(model, interfaces, [valid, sim_valid, int_valid], args.device, epochs)
    torch.save(model.cpu().state_dict(), args.out / 'morphology.pt')
