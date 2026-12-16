from typing import Dict, Iterable

import torch
from torch.nn import functional as F


def _binarize_mask(mask: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    if mask.dtype == torch.bool:
        return mask
    return mask >= threshold


def compute_binary_segmentation_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6,
    boundary_tolerance: int = 2,
) -> Dict[str, float]:
    pred_mask = _binarize_mask(prediction.float(), threshold=threshold)
    target_mask = _binarize_mask(target.float(), threshold=0.5)

    true_positive = torch.logical_and(pred_mask, target_mask).sum().item()
    false_positive = torch.logical_and(pred_mask, torch.logical_not(target_mask)).sum().item()
    false_negative = torch.logical_and(torch.logical_not(pred_mask), target_mask).sum().item()
    true_negative = torch.logical_and(
        torch.logical_not(pred_mask), torch.logical_not(target_mask)
    ).sum().item()

    pixel_count = pred_mask.numel()
    area_bias = 100.0 * (false_positive - false_negative) / pixel_count
    iou = true_positive / (true_positive + false_positive + false_negative + eps)
    dice = (2.0 * true_positive) / (2.0 * true_positive + false_positive + false_negative + eps)
    precision = true_positive / (true_positive + false_positive + eps)
    recall = true_positive / (true_positive + false_negative + eps)
    accuracy = (true_positive + true_negative) / (
        true_positive + true_negative + false_positive + false_negative + eps
    )
    boundary_iou, boundary_f1 = compute_boundary_metrics(
        pred_mask,
        target_mask,
        tolerance=boundary_tolerance,
        eps=eps,
    )

    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy),
        "boundary_iou": float(boundary_iou),
        "boundary_f1": float(boundary_f1),
        "background_iou": true_negative / (true_negative + false_positive + false_negative + eps),
        "fp_percent": 100.0 * false_positive / pixel_count,
        "fn_percent": 100.0 * false_negative / pixel_count,
        "area_bias_pp": area_bias,
        "area_mae_pp": abs(area_bias),
    }


def _as_nchw(mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    elif mask.dim() != 4:
        raise ValueError(f"Expected a 2D, 3D, or 4D mask, got shape {tuple(mask.shape)}")
    return mask.float()


def _binary_boundary(mask: torch.Tensor) -> torch.Tensor:
    mask = _as_nchw(mask)
    eroded = -F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
    return (mask - eroded).clamp(min=0.0, max=1.0) > 0.5


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    mask = _as_nchw(mask)
    if radius <= 0:
        return mask > 0.5
    kernel_size = 2 * int(radius) + 1
    return F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=radius) > 0.5


def compute_boundary_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    tolerance: int = 2,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """Return tolerant boundary IoU and boundary F1 for binary masks."""
    pred_boundary = _binary_boundary(_binarize_mask(prediction, threshold=0.5))
    target_boundary = _binary_boundary(_binarize_mask(target, threshold=0.5))
    pred_band = _dilate(pred_boundary, tolerance)
    target_band = _dilate(target_boundary, tolerance)

    intersection = torch.logical_and(pred_band, target_band).sum().item()
    union = torch.logical_or(pred_band, target_band).sum().item()
    boundary_iou = intersection / (union + eps)

    pred_count = pred_boundary.sum().item()
    target_count = target_boundary.sum().item()
    pred_match = torch.logical_and(pred_boundary, target_band).sum().item()
    target_match = torch.logical_and(target_boundary, pred_band).sum().item()
    precision = pred_match / (pred_count + eps)
    recall = target_match / (target_count + eps)
    boundary_f1 = 2.0 * precision * recall / (precision + recall + eps)
    return float(boundary_iou), float(boundary_f1)


def average_metrics(metrics_list: Iterable[Dict[str, float]]) -> Dict[str, float]:
    metrics_list = list(metrics_list)
    if not metrics_list:
        return {}

    metric_names = metrics_list[0].keys()
    return {
        metric_name: sum(metrics[metric_name] for metrics in metrics_list) / len(metrics_list)
        for metric_name in metric_names
    }
