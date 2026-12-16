from typing import Tuple, List
import numpy as np
from PIL import Image

_WEIGHT_MAP_CACHE = {}


def image_descriptor(image_np: np.ndarray) -> np.ndarray:
    image = Image.fromarray(image_np.astype(np.uint8)).resize((64, 64), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    mean = arr.mean(axis=(0, 1))
    std = arr.std(axis=(0, 1))
    gray = arr.mean(axis=2)
    hist, _ = np.histogram(gray, bins=16, range=(0.0, 1.0), density=False)
    hist = hist.astype(np.float32)
    hist = hist / max(float(hist.sum()), 1.0)
    return np.concatenate([mean, std, hist], axis=0).astype(np.float32)


def create_weight_map(patch_size: Tuple[int, int]) -> np.ndarray:
    if patch_size in _WEIGHT_MAP_CACHE:
        return _WEIGHT_MAP_CACHE[patch_size]

    height, width = patch_size
    y = np.linspace(-1, 1, height)
    x = np.linspace(-1, 1, width)
    xx, yy = np.meshgrid(x, y)
    sigma = 0.5
    weight_map = np.exp(-(xx**2 + yy**2) / (2 * sigma**2)).astype(np.float32)
    _WEIGHT_MAP_CACHE[patch_size] = weight_map
    return weight_map


def compute_grid(image_shape: Tuple[int, int], patch_size: Tuple[int, int], overlap: int) -> Tuple[List[int], List[int]]:
    height, width = image_shape
    patch_h, patch_w = patch_size
    stride_h = max(1, patch_h - overlap)
    stride_w = max(1, patch_w - overlap)

    y_coords = list(range(0, max(height - patch_h + 1, 1), stride_h))
    x_coords = list(range(0, max(width - patch_w + 1, 1), stride_w))

    if not y_coords:
        y_coords = [0]
    if not x_coords:
        x_coords = [0]

    if y_coords[-1] + patch_h < height:
        y_coords.append(max(0, height - patch_h))
    if x_coords[-1] + patch_w < width:
        x_coords.append(max(0, width - patch_w))

    return y_coords, x_coords
