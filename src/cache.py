import os
import random
from typing import Dict, List, Optional, Sequence, Tuple
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.processor import Samprocessor


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FeatureStore:
    def __init__(
        self,
        cache_dir: str,
        pairs: Sequence[Tuple[str, str]],
        model: torch.nn.Module,
        processor: Samprocessor,
        device: torch.device,
        block_indices: Sequence[int],
        memory_items: int = 8,
    ) -> None:
        self.cache_dir = ensure_dir(cache_dir)
        self.pairs = list(pairs)
        self.model = model
        self.processor = processor
        self.device = device
        self.block_indices = tuple(sorted(set(int(index) for index in block_indices)))
        self.memory_items = max(int(memory_items), 1)
        self.memory: OrderedDict[int, dict] = OrderedDict()

    def path(self, index: int) -> str:
        return os.path.join(self.cache_dir, f"{index:04d}.pt")

    def build(self) -> None:
        for index in tqdm(range(len(self.pairs)), desc=f"Caching frozen SAM features ({os.path.basename(self.cache_dir)})"):
            path = self.path(index)
            if os.path.isfile(path):
                continue
            image_path, mask_path = self.pairs[index]
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
                original_size = tuple(image.size)[::-1]
                image_tensor = self.processor.process_image(image, original_size)
            input_size = tuple(image_tensor.shape[-2:])
            input_image = self.model.preprocess(image_tensor.squeeze(0)).unsqueeze(0)
            with torch.inference_mode():
                final_embedding, intermediates = self.model.image_encoder.forward_with_intermediates(
                    input_image,
                    self.block_indices,
                )
            payload = {
                "final": final_embedding.cpu().half(),
                "intermediates": {
                    int(block): feature.cpu().half() for block, feature in intermediates.items()
                },
                "image_path": image_path,
                "mask_path": mask_path,
                "original_size": original_size,
                "input_size": input_size,
            }
            torch.save(payload, path)
            del image_tensor, input_image, final_embedding, intermediates, payload
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def get(self, index: int) -> dict:
        if index in self.memory:
            payload = self.memory.pop(index)
            self.memory[index] = payload
            return payload
        payload = torch.load(self.path(index), map_location="cpu", weights_only=True)
        self.memory[index] = payload
        while len(self.memory) > self.memory_items:
            self.memory.popitem(last=False)
        return payload

    def features(self, indices: Sequence[int], blocks: Sequence[int]) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        payloads = [self.get(index) for index in indices]
        final = torch.cat([item["final"] for item in payloads], dim=0).to(
            self.device, dtype=torch.float32, non_blocking=True
        )
        intermediates = {
            int(block): torch.cat([item["intermediates"][int(block)] for item in payloads], dim=0).to(
                self.device, dtype=torch.float32, non_blocking=True
            )
            for block in blocks
        }
        return final, intermediates

    def query_batch(self, index: int) -> List[dict]:
        payload = self.get(index)
        height, width = payload["input_size"]
        return [{
            "image": torch.empty((1, 3, height, width), dtype=torch.float32),
            "original_size": tuple(payload["original_size"]),
            "image_path": payload["image_path"],
            "mask_path": payload["mask_path"],
        }]

    def target(self, index: int) -> torch.Tensor:
        with Image.open(self.pairs[index][1]) as image:
            mask = np.asarray(image.convert("L")) > 127
        return torch.from_numpy(mask.copy()).unsqueeze(0).to(self.device)

    def support_masks(self, indices: Sequence[int], size: Tuple[int, int] = (64, 64)) -> torch.Tensor:
        masks = []
        for index in indices:
            with Image.open(self.pairs[index][1]) as image:
                resized = image.convert("L").resize((size[1], size[0]), Image.NEAREST)
                mask = (np.asarray(resized) > 127).astype(np.float32)
            masks.append(torch.from_numpy(mask).unsqueeze(0))
        return torch.stack(masks, dim=0).unsqueeze(0).to(self.device)


def sample_support_indices(pool: Sequence[int], query_index: Optional[int], shots: int, seed: int) -> List[int]:
    candidates = [index for index in pool if query_index is None or index != query_index]
    if not candidates:
        raise ValueError("Support pool is empty after excluding the query.")
    rng = random.Random(seed + (query_index if query_index is not None else 1000003))
    if len(candidates) >= shots:
        return rng.sample(candidates, shots)
    return [rng.choice(candidates) for _ in range(shots)]
