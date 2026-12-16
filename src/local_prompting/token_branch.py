from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class LocalPromptTokenBranch(nn.Module):
    """
    Support-aware sparse prompt generator for SAM's mask decoder.

    This branch does not predict the final mask by itself. It produces semantic
    prompt tokens with shape [B, T, 256], then frozen SAM/LoRA-SAM decodes those
    tokens into masks.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 128,
        num_tokens: int = 4,
        temperature: float = 0.07,
        prototype_mode: str = "positive_negative",
    ) -> None:
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.temperature = float(temperature)
        prototype_mode = str(prototype_mode).strip().lower()
        if prototype_mode not in {"positive_only", "positive_negative"}:
            raise ValueError(
                "prototype_mode must be 'positive_only' or 'positive_negative', "
                f"got {prototype_mode!r}."
            )
        self.prototype_mode = prototype_mode
        self.query_proj = nn.Conv2d(feature_dim, hidden_dim, kernel_size=1)
        self.support_proj = nn.Conv2d(feature_dim, hidden_dim, kernel_size=1)
        context_dim = hidden_dim * 3 + 4
        self.token_mlp = nn.Sequential(
            nn.Linear(context_dim, hidden_dim * 2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, self.num_tokens * feature_dim),
        )
        self.token_norm = nn.LayerNorm(feature_dim)

    @staticmethod
    def _resize_mask(mask: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        return F.interpolate(mask.float(), size=size, mode="nearest")

    def _masked_prototypes(
        self,
        support_features: torch.Tensor,
        support_masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, shots, channels, height, width = support_features.shape
        masks = self._resize_mask(
            support_masks.view(batch_size * shots, 1, *support_masks.shape[-2:]),
            (height, width),
        )
        features = support_features.view(batch_size * shots, channels, height, width)
        pos_weight = masks
        neg_weight = 1.0 - masks

        pos_den = pos_weight.sum(dim=(-1, -2), keepdim=True).clamp(min=1.0)
        neg_den = neg_weight.sum(dim=(-1, -2), keepdim=True).clamp(min=1.0)
        pos_proto = (features * pos_weight).sum(dim=(-1, -2), keepdim=True) / pos_den
        neg_proto = (features * neg_weight).sum(dim=(-1, -2), keepdim=True) / neg_den

        pos_proto = pos_proto.view(batch_size, shots, channels).mean(dim=1)
        neg_proto = neg_proto.view(batch_size, shots, channels).mean(dim=1)
        return pos_proto, neg_proto

    def forward(
        self,
        query_features: torch.Tensor,
        support_features: Optional[torch.Tensor],
        support_masks: Optional[torch.Tensor],
        precomputed_support_prototypes: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        query_proj = F.normalize(self.query_proj(query_features), dim=1)
        batch_size, _, feat_h, feat_w = query_proj.shape
        if precomputed_support_prototypes is not None:
            pos_proto, neg_proto = precomputed_support_prototypes
            if pos_proto.shape[0] != batch_size or neg_proto.shape != pos_proto.shape:
                raise ValueError(
                    "Precomputed support prototypes must match the query batch and each other."
                )
        else:
            if support_features is None or support_masks is None:
                raise ValueError(
                    "support_features and support_masks are required when support prototypes are not provided."
                )
            if support_features.dim() != 5:
                raise ValueError(
                    f"Expected support_features [B, K, C, H, W], got {tuple(support_features.shape)}"
                )
            shots = support_features.shape[1]
            if shots <= 8:
                flat_support = support_features.view(
                    -1,
                    support_features.shape[2],
                    support_features.shape[3],
                    support_features.shape[4],
                )
                support_proj = self.support_proj(flat_support)
                support_proj = support_proj.view(batch_size, shots, -1, feat_h, feat_w)
                pos_proto, neg_proto = self._masked_prototypes(support_proj, support_masks)
            else:
                pos_proto = neg_proto = None
                for start in range(0, shots, 4):
                    end = min(start + 4, shots)
                    flat_support = support_features[:, start:end].reshape(
                        -1,
                        support_features.shape[2],
                        support_features.shape[3],
                        support_features.shape[4],
                    )
                    support_proj = self.support_proj(flat_support).view(
                        batch_size, end - start, -1, feat_h, feat_w
                    )
                    chunk_pos, chunk_neg = self._masked_prototypes(
                        support_proj, support_masks[:, start:end]
                    )
                    weight = float(end - start) / shots
                    pos_proto = chunk_pos * weight if pos_proto is None else pos_proto + chunk_pos * weight
                    neg_proto = chunk_neg * weight if neg_proto is None else neg_proto + chunk_neg * weight

        pos_proto_norm = F.normalize(pos_proto, dim=1).view(batch_size, -1, 1, 1)
        pos_sim = (query_proj * pos_proto_norm).sum(dim=1, keepdim=True) / self.temperature
        if self.prototype_mode == "positive_negative":
            neg_proto_norm = F.normalize(neg_proto, dim=1).view(batch_size, -1, 1, 1)
            neg_sim = (query_proj * neg_proto_norm).sum(dim=1, keepdim=True) / self.temperature
        else:
            neg_proto = torch.zeros_like(neg_proto)
            neg_sim = torch.zeros_like(pos_sim)
        contrast = pos_sim - neg_sim

        query_global = query_proj.mean(dim=(-1, -2))
        contrast_stats = torch.cat(
            [
                pos_sim.mean(dim=(-1, -2)),
                neg_sim.mean(dim=(-1, -2)),
                contrast.mean(dim=(-1, -2)),
                contrast.amax(dim=(-1, -2)),
            ],
            dim=1,
        )
        context = torch.cat([query_global, pos_proto, neg_proto, contrast_stats], dim=1)
        tokens = self.token_mlp(context).view(batch_size, self.num_tokens, -1)
        tokens = self.token_norm(tokens)
        return {
            "semantic_prompt_embeddings": tokens,
            "pos_similarity": pos_sim,
            "neg_similarity": neg_sim,
            "contrast": contrast,
        }
