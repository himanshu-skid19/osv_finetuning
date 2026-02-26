"""
LoRA (Low-Rank Adaptation) for ViTEncoder attention and MLP layers.

Public API
----------
LoRALinear(linear, rank, alpha)
inject_lora(encoder, rank, alpha, target_modules={'qkv', 'proj'})
freeze_non_lora(encoder)
get_lora_params(encoder)     -> list[Parameter]
count_lora_params(encoder)   -> dict
save_lora_weights(encoder, path)
load_lora_weights(encoder, path, device)

Supported target_modules
------------------------
Attention:  'qkv'   block.attn.qkv   (embed_dim  → 3*embed_dim)
            'proj'  block.attn.proj  (embed_dim  → embed_dim)
MLP:        'fc1'   block.mlp.fc1    (embed_dim  → mlp_dim)
            'fc2'   block.mlp.fc2    (mlp_dim    → embed_dim)
"""

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """
    Wraps an existing nn.Linear with a trainable low-rank adapter.

    forward(x) = linear(x) + (x @ lora_A.T @ lora_B.T) * (alpha / rank)

    The original linear layer is kept frozen.  lora_B is initialised to
    zero so the adapter contributes nothing at the start of training —
    the pretrained behaviour is exactly preserved on the first forward pass.
    """

    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        d_in  = linear.in_features
        d_out = linear.out_features
        self.linear = linear          # original frozen weights
        self.rank   = rank
        self.alpha  = alpha
        self.scale  = alpha / rank    # applied at runtime

        # LoRA matrices — only these will be trained
        self.lora_A = nn.Parameter(torch.empty(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))

        # Kaiming-uniform init for A; B stays zero → delta = 0 initially
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base output (frozen weights)
        out = self.linear(x)
        # Low-rank delta: x @ A^T @ B^T = (x A^T) B^T
        delta = (x @ self.lora_A.t()) @ self.lora_B.t()
        return out + delta * self.scale


def inject_lora(
    encoder,
    rank: int,
    alpha: float,
    target_modules: set = frozenset({'qkv', 'proj'}),
) -> None:
    """
    Replace target linears in all transformer blocks with LoRALinear.
    Modifies encoder in-place.

    Supported targets:
        Attention : 'qkv', 'proj'
        MLP       : 'fc1', 'fc2'
    """
    for block in encoder.blocks:
        attn = block.attn
        mlp  = block.mlp
        if 'qkv' in target_modules:
            attn.qkv  = LoRALinear(attn.qkv,  rank=rank, alpha=alpha)
        if 'proj' in target_modules:
            attn.proj = LoRALinear(attn.proj, rank=rank, alpha=alpha)
        if 'fc1' in target_modules:
            mlp.fc1   = LoRALinear(mlp.fc1,   rank=rank, alpha=alpha)
        if 'fc2' in target_modules:
            mlp.fc2   = LoRALinear(mlp.fc2,   rank=rank, alpha=alpha)


def freeze_non_lora(encoder) -> None:
    """
    Freeze every encoder parameter that is NOT a LoRA A/B matrix.
    After this call only lora_A and lora_B Parameters will have
    requires_grad=True.
    """
    for name, param in encoder.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)


def get_lora_params(encoder) -> list:
    """Return all LoRA A/B parameters from the encoder."""
    return [
        p for name, p in encoder.named_parameters()
        if 'lora_A' in name or 'lora_B' in name
    ]


def count_lora_params(encoder) -> dict:
    """Return {'lora': N, 'frozen': M, 'total': N+M}."""
    lora_n   = 0
    frozen_n = 0
    for name, p in encoder.named_parameters():
        if 'lora_A' in name or 'lora_B' in name:
            lora_n += p.numel()
        else:
            frozen_n += p.numel()
    return {'lora': lora_n, 'frozen': frozen_n, 'total': lora_n + frozen_n}


def save_lora_weights(encoder, path: str) -> None:
    """
    Save only the lora_A / lora_B entries — a tiny checkpoint.
    """
    lora_state = {
        name: param.data
        for name, param in encoder.named_parameters()
        if 'lora_A' in name or 'lora_B' in name
    }
    torch.save(lora_state, path)


def load_lora_weights(encoder, path: str, device: torch.device) -> None:
    """
    Load LoRA weights into an encoder that already has LoRA injected.
    """
    lora_state = torch.load(path, map_location=device)
    current = dict(encoder.named_parameters())
    missing, unexpected = [], []

    for name, data in lora_state.items():
        if name in current:
            current[name].data.copy_(data)
        else:
            unexpected.append(name)

    for name in current:
        if ('lora_A' in name or 'lora_B' in name) and name not in lora_state:
            missing.append(name)

    if missing:
        print(f"  WARNING load_lora_weights: missing keys: {missing}")
    if unexpected:
        print(f"  WARNING load_lora_weights: unexpected keys: {unexpected}")
