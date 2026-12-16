"""Fit the three parts of MatGuide-SAM using the supplied split."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm

from src.cache import FeatureStore, sample_support_indices, set_seed
from src.local_prompting.losses import _as_mask_tensor, soft_dice_loss
from src.local_prompting.pipeline import decode_with_semantic_prompt_tokens
from src.metrics import average_metrics, compute_binary_segmentation_metrics
from src.model import BLOCKS, LORA, ROOT, backbone, prompt_modules
from src.processor import Samprocessor


def fit_lora(args, pairs):
    adapter = backbone(args.sam, args.device)
    model = adapter.sam.train()
    model.prompt_encoder.requires_grad_(False)
    model.mask_decoder.requires_grad_(False)
    processor = Samprocessor(model)
    optimizer = torch.optim.Adam(model.image_encoder.parameters(), lr=1e-4)
    for epoch in range(args.epochs or 50):
        order = torch.randperm(len(pairs)).tolist()
        for start in tqdm(range(0, len(order), 2), desc=f'LoRA {epoch+1}'):
            optimizer.zero_grad(set_to_none=True)
            indices = order[start:start+2]
            # Accumulate the two per-image Tversky losses to limit peak memory.
            for index in indices:
                image, mask = pairs[index]
                with Image.open(image) as img, Image.open(mask) as gt:
                    sample = processor(img.convert('RGB'), img.size[::-1])
                    target = torch.from_numpy(np.array(gt.convert('1'))).to(args.device).float()
                p = model([sample], multimask_output=False)[0]['low_res_logits'].sigmoid()
                tp = (p * target).sum()
                fp = (p * (1 - target)).sum()
                fn = ((1 - p) * target).sum()
                loss = 1 - (tp + 1e-5) / (tp + 0.7 * fp + 0.3 * fn + 1e-5)
                (loss / len(indices)).backward()
            optimizer.step()
    adapter.save_lora_parameters(str(args.out / LORA))


def prompt_forward(model, store, index, pool, prompt, fusion):
    support = sample_support_indices(pool, index, 2, 42 + index)
    query = fusion(*store.features([index], BLOCKS))
    features = fusion(*store.features(support, BLOCKS)).unsqueeze(0)
    tokens = prompt(query_features=query, support_features=features,
                    support_masks=store.support_masks(support))['semantic_prompt_embeddings']
    return decode_with_semantic_prompt_tokens(model, store.query_batch(index), query, tokens)[0]


@torch.no_grad()
def validate(store, validation, predict):
    rows = []
    for index in validation:
        logits = predict(index)
        target = _as_mask_tensor(store.target(index), logits.shape[-2:])
        rows.append(compute_binary_segmentation_metrics(logits.sigmoid(), target))
    return average_metrics(rows)


def fit_prompt(args, model, store, train, val):
    set_seed(42)
    prompt, fusion = prompt_modules(args.device)
    if args.stage == 'foreground':
        prompt.prototype_mode = 'positive_only'
    optimizer = torch.optim.AdamW([*prompt.parameters(), *fusion.parameters()], lr=1e-4, weight_decay=1e-4)
    best = (-1., -1., -1.)

    def predict(index):
        return prompt_forward(model, store, index, train, prompt, fusion)

    for epoch in range(1, (args.epochs or 10) + 1):
        prompt.train()
        fusion.train()
        order = train.copy()
        random.Random(42 + epoch).shuffle(order)
        for index in tqdm(order, desc=f'Prompt {epoch}'):
            optimizer.zero_grad(set_to_none=True)
            logits = predict(index)
            target = _as_mask_tensor(store.target(index), logits.shape[-2:])
            loss = F.binary_cross_entropy_with_logits(logits, target) + soft_dice_loss(logits, target)
            loss.backward()
            optimizer.step()
        prompt.eval()
        fusion.eval()
        metrics = validate(store, val, predict)
        print(epoch, metrics)
        score = tuple(metrics[k] for k in ('iou', 'dice', 'boundary_iou'))
        if score > best:
            best = score
            torch.save({'local_prompt_token_branch': prompt.state_dict(),
                        'multiscale_feature_fusion': fusion.state_dict()}, args.out / (args.stage + '.pt'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['lora', 'prompt', 'foreground', 'decoder'])
    parser.add_argument('--sam', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=ROOT / 'weights')
    parser.add_argument('--out', type=Path, default=Path('runs'))
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device', type=torch.device, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    data = ROOT / 'dataset'
    split = json.loads((data / 'split.json').read_text())
    train = [r['index'] for r in split['train']]
    val = [r['index'] for r in split['validation']]
    rows = sorted(split['train'] + split['validation'], key=lambda row: row['index'])
    pairs = [(str(data / 'train/images' / r['image']), str(data / 'train/masks' / r['image'])) for r in rows]
    if args.stage == 'lora':
        return fit_lora(args, pairs)
    if args.stage == 'decoder':
        from train_decoder import fit_decoder
        return fit_decoder(args, split)
    lora = args.weights / LORA
    model = backbone(args.sam, args.device, lora).sam
    key = hashlib.sha256(lora.read_bytes())
    for path in [args.sam, *(Path(p) for pair in pairs for p in pair)]:
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1048576), b''):
                key.update(chunk)
    cache = args.out / 'cache' / key.hexdigest()[:16]
    store = FeatureStore(str(cache / 'encoder'), pairs, model, Samprocessor(model), args.device, BLOCKS)
    store.build()
    fit_prompt(args, model, store, train, val)


if __name__ == '__main__':
    main()
