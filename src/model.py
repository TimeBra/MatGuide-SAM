from pathlib import Path

import torch

from src.local_prompting import LocalPromptTokenBranch, MultiScaleFeatureFusion
from src.lora import LoRA_sam
from src.segment_anything import build_sam_vit_b

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = (5, 8, 11)
LORA = 'lora_rank64.safetensors'


def backbone(checkpoint, device, lora=None):
    adapter = LoRA_sam(build_sam_vit_b(checkpoint=str(checkpoint)), 64)
    if lora is not None:
        adapter.load_lora_parameters(str(lora))
        adapter.sam.requires_grad_(False).eval()
    return adapter.to(device)


def prompt_modules(device, checkpoint=None):
    prompt = LocalPromptTokenBranch()
    fusion = MultiScaleFeatureFusion(BLOCKS)
    if checkpoint is not None:
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        prompt.load_state_dict(state['local_prompt_token_branch'])
        fusion.load_state_dict(state['multiscale_feature_fusion'])
        prompt.requires_grad_(False).eval()
        fusion.requires_grad_(False).eval()
    return prompt.to(device), fusion.to(device)
