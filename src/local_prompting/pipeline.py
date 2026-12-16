from typing import Any, Dict, List, Tuple
import torch


def decode_with_semantic_prompt_tokens(
    model: torch.nn.Module,
    batch: List[Dict[str, Any]],
    query_features: torch.Tensor,
    semantic_prompt_embeddings: torch.Tensor,
    multimask_output: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    decoded_logits = []
    decoded_ious = []
    for sample, curr_embedding, curr_tokens in zip(batch, query_features, semantic_prompt_embeddings):
        sparse_embeddings, dense_embeddings = model.prompt_encoder(
            points=None,
            boxes=None,
            masks=None,
            semantic_prompt_embeddings=curr_tokens.unsqueeze(0),
        )
        low_res_masks, iou_predictions = model.mask_decoder(
            image_embeddings=curr_embedding.unsqueeze(0),
            image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
        )
        masks = model.postprocess_masks(
            low_res_masks,
            input_size=sample["image"].shape[-2:],
            original_size=sample["original_size"],
        )
        if multimask_output:
            best_index = int(iou_predictions.detach().float().argmax(dim=1).item())
            masks = masks[:, best_index : best_index + 1]
            iou_predictions = iou_predictions[:, best_index : best_index + 1]
        decoded_logits.append(masks)
        decoded_ious.append(iou_predictions)
    return torch.cat(decoded_logits, dim=0), torch.cat(decoded_ious, dim=0)
