from typing import Dict, Iterable, Mapping, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class _ScaleProjection(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.projection = nn.Conv2d(input_dim, output_dim, kernel_size=1, bias=False)
        self.activation = nn.GELU()
        self.refine = nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1, bias=False)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        if feature.dim() != 4:
            raise ValueError(f"Expected intermediate feature [B, H, W, C], got {tuple(feature.shape)}")
        feature = self.norm(feature).permute(0, 3, 1, 2).contiguous()
        return self.refine(self.activation(self.projection(feature)))


class MultiScaleFeatureFusion(nn.Module):
    """Residual multi-scale fusion compatible with SAM's 256-channel decoder.

    Every residual gate starts at zero. Before this module is trained, its output
    is therefore exactly the legacy SAM neck embedding, which provides a safe
    rollback path for existing checkpoints and inference code.
    """

    def __init__(
        self,
        block_indices: Iterable[int],
        input_dim: int = 768,
        output_dim: int = 256,
        fusion: str = "weighted_sum",
    ) -> None:
        super().__init__()
        self.block_indices = tuple(sorted({int(index) for index in block_indices}))
        if not self.block_indices:
            raise ValueError("Multi-scale fusion requires at least one block index.")
        if fusion != "weighted_sum":
            raise ValueError(f"Unsupported multi-scale fusion mode: {fusion}")
        self.output_dim = int(output_dim)
        self.fusion = fusion
        self.projections = nn.ModuleDict(
            {
                str(index): _ScaleProjection(int(input_dim), self.output_dim)
                for index in self.block_indices
            }
        )
        self.residual_gates = nn.Parameter(torch.zeros(len(self.block_indices)))

    def forward(
        self,
        final_embedding: torch.Tensor,
        intermediate_features: Mapping[int, torch.Tensor],
    ) -> torch.Tensor:
        if final_embedding.dim() != 4 or final_embedding.shape[1] != self.output_dim:
            raise ValueError(
                f"Expected final embedding [B, {self.output_dim}, H, W], "
                f"got {tuple(final_embedding.shape)}"
            )

        target_size = final_embedding.shape[-2:]
        residual = torch.zeros_like(final_embedding)
        gates = torch.tanh(self.residual_gates)
        for position, index in enumerate(self.block_indices):
            if index not in intermediate_features:
                raise KeyError(f"Missing SAM block feature {index}.")
            projected = self.projections[str(index)](intermediate_features[index])
            if projected.shape[-2:] != target_size:
                projected = F.interpolate(projected, size=target_size, mode="bilinear", align_corners=False)
            residual = residual + gates[position] * projected
        return final_embedding + residual / float(len(self.block_indices))

    def gate_values(self) -> Dict[int, float]:
        values = torch.tanh(self.residual_gates.detach()).cpu().tolist()
        return {index: float(value) for index, value in zip(self.block_indices, values)}
