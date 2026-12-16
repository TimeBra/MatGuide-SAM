import argparse
import csv
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.images import compute_grid, create_weight_map, image_descriptor
from src.local_prompting.pipeline import decode_with_semantic_prompt_tokens
from src.metrics import average_metrics, compute_binary_segmentation_metrics
from src.model import BLOCKS, LORA, ROOT, backbone, prompt_modules
from src.local_prompting.hypothesis_decoder import MorphologyDecoder
from src.segment_anything.modeling.image_encoder import add_decomposed_rel_pos
from src.processor import Samprocessor

TEST_COUNTS = {'internal': 12, 'Grain': 165, 'EMPS': 94}


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'))


def attention_by_head(self, x):
    # Heads attend independently. Keep all spatial keys for every query.
    b, h, w, channels = x.shape
    qkv = self.qkv(x).reshape(b, h*w, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    heads = []
    for q, k, v in qkv.reshape(3, b*self.num_heads, h*w, -1).split(3, dim=1):
        logits = (q * self.scale) @ k.transpose(-2, -1)
        if self.use_rel_pos:
            logits = add_decomposed_rel_pos(logits, q, self.rel_pos_h, self.rel_pos_w, (h, w), (h, w))
        heads.append(logits.softmax(-1) @ v)
        del logits
    out = torch.cat(heads).view(b, self.num_heads, h, w, -1)
    return self.proj(out.permute(0, 2, 3, 1, 4).reshape(b, h, w, channels))


class PromptPredictor:
    def __init__(self, checkpoint, weights, device):
        self.sam = backbone(checkpoint, device, weights / LORA).sam
        for block in self.sam.image_encoder.blocks:
            if block.window_size == 0:
                block.attn.forward = MethodType(attention_by_head, block.attn)
        self.processor = Samprocessor(self.sam)
        self.branches = [prompt_modules(device, weights / name) for name in ('prompt.pt', 'foreground.pt')]
        self.branches[1][0].prototype_mode = 'positive_only'
        self.pairs = sorted((ROOT / 'dataset/train/images').glob('*.jpg'), key=lambda p: p.name.lower())
        self.cache = {}

    def encode(self, sample):
        image = self.sam.preprocess(sample['image'].squeeze(0)).unsqueeze(0)
        features = self.sam.image_encoder.forward_with_intermediates(image, BLOCKS)
        return [fusion(*features) for _, fusion in self.branches]

    def prototypes(self, index):
        if index not in self.cache:
            path = self.pairs[index]
            image = Image.fromarray(rgb(path))
            sample = self.processor(image, image.size[::-1])
            size = tuple(sample['image'].shape[-2:])[::-1]
            with Image.open(path.parent.parent / 'masks' / path.name) as mask:
                values = np.array(mask.convert('1').resize(size, Image.NEAREST), dtype=np.float32)
            target = torch.from_numpy(values)[None, None, None].to(self.sam.device)
            entry = []
            for (branch, _), feature in zip(self.branches, self.encode(sample)):
                projected = branch.support_proj(feature).unsqueeze(1)
                entry.extend(branch._masked_prototypes(projected, target))
            self.cache[index] = entry
        return self.cache[index]

    def patch_probability(self, patch, prototypes):
        sample = self.processor(patch, patch.size[::-1])
        predictions = []
        for j, ((branch, _), query) in enumerate(zip(self.branches, self.encode(sample))):
            tokens = branch(query, None, None, prototypes[2*j:2*j+2])['semantic_prompt_embeddings']
            logits, _ = decode_with_semantic_prompt_tokens(self.sam, [sample], query, tokens)
            predictions.append(logits.sigmoid()[0, 0].cpu().numpy())
        return np.stack(predictions)

    @torch.inference_mode()
    def probability_maps(self, image, indices):
        features = [self.prototypes(i) for i in indices]
        prototypes = tuple(torch.stack(group, 1).cpu().mean(1).to(self.sam.device) for group in zip(*features))
        shape = image.shape[:2]
        probabilities = np.zeros((2, *shape), np.float32)
        weights = np.zeros(shape, np.float32)
        ys, xs = compute_grid(shape, (512, 512), 64)
        kernel = create_weight_map((512, 512))
        for y in ys:
            for x in xs:
                area = np.s_[y:y+512, x:x+512]
                patch = Image.fromarray(np.ascontiguousarray(image[area]))
                weight = kernel[:patch.height, :patch.width]
                probabilities[(slice(None), *area)] += self.patch_probability(patch, prototypes) * weight
                weights[area] += weight
        return probabilities / weights


class MatGuideSAM(PromptPredictor):
    def __init__(self, checkpoint, weights, device):
        super().__init__(checkpoint, weights, device)
        self.decoder = MorphologyDecoder()
        self.decoder.load_state_dict(torch.load(weights / 'morphology.pt', weights_only=True, map_location='cpu'))
        self.decoder.to(device).eval()

    @torch.inference_mode()
    def predict(self, image, shots=54, enabled=True):
        if not 1 <= shots <= len(self.pairs):
            raise ValueError('Invalid support count')
        indices = list(range(len(self.pairs)))
        if shots < len(indices):
            descriptor = image_descriptor(image)
            indices.sort(key=lambda i: np.linalg.norm(descriptor - image_descriptor(rgb(self.pairs[i]))))
        maps = self.probability_maps(image, indices[:shots])
        gray = np.array(Image.fromarray(image).convert('L'))
        prediction = self.decoder(torch.as_tensor(gray, device=self.sam.device).float()[None, None] / 255,
                                  torch.from_numpy(maps)[None].to(self.sam.device), enabled=enabled)
        return (prediction[0, 0].cpu().numpy() > .5).astype(np.uint8) * 255


def evaluation_rows(selection):
    sources = list(TEST_COUNTS) if selection == 'all' else [selection]
    with (ROOT / 'dataset/manifest.csv').open(encoding='utf8', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['source'] in sources]
    for source in sources:
        names = [r['image'] for r in rows if r['source'] == source]
        if len(names) != TEST_COUNTS[source] or len(set(names)) != len(names):
            raise ValueError(f'Incomplete or duplicate entries for {source} in dataset/manifest.csv')
    return rows


def write_results(dest, rows, scores):
    with (dest / 'metrics.csv').open('w', newline='', encoding='utf8') as output:
        writer = csv.DictWriter(output, fieldnames=['source', 'image', *scores[0]])
        writer.writeheader()
        for row, score in zip(rows, scores):
            writer.writerow(dict(source=row['source'], image=row['image'], **score))
        writer.writerow(dict(source='mean', image='', **average_metrics(scores)))

    groups = {}
    for row, score in zip(rows, scores):
        groups.setdefault(row['source'], []).append(score)
    means = {name: average_metrics(group) for name, group in groups.items()}
    with (dest / 'summary.csv').open('w', newline='', encoding='utf8') as output:
        writer = csv.DictWriter(output, fieldnames=['source', 'images', *scores[0]])
        writer.writeheader()
        for name, values in means.items():
            writer.writerow(dict(source=name, images=len(groups[name]), **values))
        if len(groups) > 1:
            writer.writerow(dict(source='pooled', images=len(rows), **average_metrics(scores)))
            writer.writerow(dict(source='dataset_mean', images=len(rows), **average_metrics(means.values())))


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument('--sam', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=ROOT / 'weights')
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--shots', type=int)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--image', type=Path)
    group.add_argument('--set', choices=[*TEST_COUNTS, 'all'])
    args = parser.parse_args()
    shots = args.shots if args.shots is not None else 54
    model = MatGuideSAM(args.sam, args.weights, torch.device(args.device))
    if args.image:
        args.out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(model.predict(rgb(args.image), shots)).save(args.out / (args.image.stem + '_mask.png'))
        return
    dest = args.out / f'{args.set}_{shots}shot'
    rows = evaluation_rows(args.set)
    scores = []
    for row in tqdm(rows):
        folder = ROOT / 'dataset' / row['source']
        target = dest / row['source']
        target.mkdir(parents=True, exist_ok=True)
        result = model.predict(rgb(folder / 'images' / row['image']), shots)
        Image.fromarray(result).save(target / (Path(row['image']).stem + '.png'))
        with Image.open(folder / 'masks' / row['mask']) as mask:
            gt = np.asarray(mask.convert('L'))
        if result.shape != gt.shape:
            raise ValueError(f"Mask size mismatch for {row['image']}")
        scores.append(compute_binary_segmentation_metrics(torch.from_numpy(result > 0)[None,None],
                      torch.from_numpy(gt > (0 if gt.max() <= 1 else 127))[None,None]))
    write_results(dest, rows, scores)
    print((dest / 'summary.csv').read_text(encoding='utf8'))


if __name__ == '__main__':
    main()
