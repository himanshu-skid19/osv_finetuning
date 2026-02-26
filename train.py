"""
Training utilities for OSV fine-tuning.

Public API
----------
freeze_encoder(model)
unfreeze_encoder(model)
get_encoder_layer_groups(model) -> list[list[Parameter]]
unfreeze_encoder_layerwise(model, epoch, unfreeze_start_epoch, unfreeze_rate) -> int
get_lr(epoch, ...) -> (head_lr, encoder_lr)
update_lr(optimizer, epoch, ...)
get_lambda_weights(epoch) -> (lambda1, lambda2)
train_one_epoch(...) -> dict
validate(...) -> dict
save_checkpoint(...)
load_checkpoint(...) -> start_epoch
"""

import math
import os
from typing import Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Encoder freeze / unfreeze
# ─────────────────────────────────────────────────────────────────────────────

def freeze_encoder(model: nn.Module) -> None:
    """Freeze all parameters inside model.encoder."""
    for p in model.encoder.parameters():
        p.requires_grad_(False)


def unfreeze_encoder(model: nn.Module) -> None:
    """Unfreeze all parameters inside model.encoder."""
    for p in model.encoder.parameters():
        p.requires_grad_(True)


# ─────────────────────────────────────────────────────────────────────────────
# Layer-wise gradual unfreezing
# ─────────────────────────────────────────────────────────────────────────────

def get_encoder_layer_groups(model: nn.Module) -> list:
    """
    Split encoder parameters into ordered groups for layer-wise unfreezing.

    Groups are ordered top (closest to output) → bottom (closest to input),
    following the ULMFiT convention: unfreeze task-specific layers first,
    low-level input features last.

    For a 12-block ViT the 13 groups are:
        Group  0 (top)   : norm + blocks[11]
        Group  1         : blocks[10]
        ...
        Group 10         : blocks[1]
        Group 11         : blocks[0]
        Group 12 (bottom): patch_embed + cls_token + pos_embed

    Returns:
        List of parameter lists, one per group.  Each list contains
        nn.Parameter objects (suitable for requires_grad_ calls).
    """
    enc = model.encoder
    n = len(enc.blocks)
    groups = []

    # Top: final layer norm + last transformer block
    groups.append(
        list(enc.norm.parameters()) + list(enc.blocks[n - 1].parameters())
    )

    # Middle blocks, descending index
    for i in range(n - 2, 0, -1):
        groups.append(list(enc.blocks[i].parameters()))

    # Bottom: first transformer block + patch embedding + positional params
    groups.append(
        list(enc.blocks[0].parameters())
        + list(enc.patch_embed.parameters())
        + [enc.cls_token, enc.pos_embed]
    )

    return groups


def unfreeze_encoder_layerwise(
    model: nn.Module,
    epoch: int,
    unfreeze_start_epoch: int,
    unfreeze_rate: int = 1,
) -> int:
    """
    Unfreeze encoder layer groups top-to-bottom, `unfreeze_rate` groups per epoch.

    Call once per epoch from the training loop.  The function is idempotent —
    calling it again for the same epoch leaves the state unchanged.

    Args:
        model                : OSVFinetuner (contains model.encoder : ViTEncoder).
        epoch                : Current training epoch (0-indexed).
        unfreeze_start_epoch : First epoch at which unfreezing begins.
        unfreeze_rate        : Number of layer groups to unfreeze per epoch (default 1).

    Returns:
        n_unfrozen : Number of groups currently active (useful for logging).
    """
    groups = get_encoder_layer_groups(model)
    n_groups = len(groups)
    epochs_elapsed = epoch - unfreeze_start_epoch     # 0 on the first call
    n_unfrozen = min((epochs_elapsed + 1) * unfreeze_rate, n_groups)

    for i, params in enumerate(groups):
        active = i < n_unfrozen
        for p in params:
            p.requires_grad_(active)

    return n_unfrozen


# ─────────────────────────────────────────────────────────────────────────────
# Learning-rate schedule
# ─────────────────────────────────────────────────────────────────────────────

def get_lr(
    epoch: int,
    base_lr: float,
    total_epochs: int,
    encoder_lr_factor: float = 0.1,
    encoder_unfreeze_epoch: int = 5,
    warmup_epochs: int = 2,
) -> tuple:
    """
    Cosine LR schedule with linear warm-up.

    Head LR:
      • Epochs 0 … warmup_epochs-1  : linear warm-up from base_lr/warmup_epochs to base_lr.
      • Epochs warmup_epochs … end  : cosine decay from base_lr to 0.

    Encoder LR:
      • Epochs 0 … encoder_unfreeze_epoch-1 : 0 (encoder is frozen).
      • Epochs encoder_unfreeze_epoch … end : same cosine schedule as head
        but scaled by encoder_lr_factor (i.e., 10× smaller).

    Returns:
        (head_lr, encoder_lr)
    """
    if epoch < warmup_epochs:
        head_factor = (epoch + 1) / max(warmup_epochs, 1)
    else:
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        head_factor = 0.5 * (1.0 + math.cos(math.pi * progress))

    head_lr = base_lr * head_factor

    if epoch < encoder_unfreeze_epoch:
        enc_lr = 0.0
    else:
        enc_progress = (epoch - encoder_unfreeze_epoch) / max(
            total_epochs - encoder_unfreeze_epoch, 1
        )
        enc_factor = 0.5 * (1.0 + math.cos(math.pi * enc_progress))
        enc_lr = base_lr * encoder_lr_factor * enc_factor

    return head_lr, enc_lr


def update_lr(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    base_lr: float,
    total_epochs: int,
    encoder_lr_factor: float = 0.1,
    encoder_unfreeze_epoch: int = 5,
    warmup_epochs: int = 2,
) -> tuple:
    """Compute and apply the per-epoch learning rates to optimizer param groups."""
    head_lr, enc_lr = get_lr(
        epoch, base_lr, total_epochs,
        encoder_lr_factor, encoder_unfreeze_epoch, warmup_epochs,
    )
    for pg in optimizer.param_groups:
        if pg.get('name') == 'encoder':
            pg['lr'] = enc_lr
        else:
            pg['lr'] = head_lr
    return head_lr, enc_lr


# ─────────────────────────────────────────────────────────────────────────────
# Loss weights (λ-annealing schedule from the paper)
# ─────────────────────────────────────────────────────────────────────────────

def get_lambda_weights(epoch: int) -> tuple:
    """
    Return (λ1, λ2) for the total loss  λ1·L_SupCon + λ2·L_MSE.

    Phase 1 — epochs  0– 4 (enc frozen)   : (1.0, 0.5)
    Phase 2 — epochs  5+   (enc unfrozen) : (1.0, 0.3)

    Note: λ2 is held at 0.3 throughout phase 2 (not reduced to 0.1 at epoch 20)
    to prevent the contrastive loss from dominating too aggressively in later epochs.
    """
    if epoch < 5:
        return 1.0, 0.5
    else:
        return 1.0, 0.3


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    log_freq: int = 20,
    wandb_run=None,
    global_step: int = 0,
) -> dict:
    """
    Train for one epoch.

    Returns:
        metrics dict with keys: loss, loss_supcon, loss_mse, global_step
    """
    model.train()
    lambda1, lambda2 = get_lambda_weights(epoch)

    total_loss    = 0.0
    total_supcon  = 0.0
    total_mse     = 0.0
    n_batches     = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [train]", leave=False)
    for batch_idx, (episode_images, writer_labels) in enumerate(pbar):
        # episode_images : (W_b, R+1, C, H, W)
        # writer_labels  : (W_b,)
        episode_images = episode_images.to(device, non_blocking=True)
        writer_labels  = writer_labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with autocast():
                loss_supcon, loss_mse = model(episode_images, writer_labels)
                loss = lambda1 * loss_supcon + lambda2 * loss_mse
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_supcon, loss_mse = model(episode_images, writer_labels)
            loss = lambda1 * loss_supcon + lambda2 * loss_mse
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            optimizer.step()

        total_loss   += loss.item()
        total_supcon += loss_supcon.item()
        total_mse    += loss_mse.item()
        n_batches    += 1
        global_step  += 1

        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            sc=f"{loss_supcon.item():.4f}",
            mse=f"{loss_mse.item():.4f}",
        )

        if wandb_run is not None and (batch_idx + 1) % log_freq == 0:
            wandb_run.log({
                'train/loss_step'   : loss.item(),
                'train/supcon_step' : loss_supcon.item(),
                'train/mse_step'    : loss_mse.item(),
                'global_step'       : global_step,
            })

    metrics = {
        'loss'        : total_loss   / max(n_batches, 1),
        'loss_supcon' : total_supcon / max(n_batches, 1),
        'loss_mse'    : total_mse    / max(n_batches, 1),
        'global_step' : global_step,
    }
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Validation loop
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    epoch: int,
    device: torch.device,
) -> dict:
    """
    Validate for one epoch.

    Returns:
        metrics dict with keys: loss, loss_supcon, loss_mse
    """
    model.eval()
    lambda1, lambda2 = get_lambda_weights(epoch)

    total_loss   = 0.0
    total_supcon = 0.0
    total_mse    = 0.0
    n_batches    = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [val]  ", leave=False)
    for episode_images, writer_labels in pbar:
        episode_images = episode_images.to(device, non_blocking=True)
        writer_labels  = writer_labels.to(device, non_blocking=True)

        loss_supcon, loss_mse = model(episode_images, writer_labels)
        loss = lambda1 * loss_supcon + lambda2 * loss_mse

        total_loss   += loss.item()
        total_supcon += loss_supcon.item()
        total_mse    += loss_mse.item()
        n_batches    += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    metrics = {
        'loss'        : total_loss   / max(n_batches, 1),
        'loss_supcon' : total_supcon / max(n_batches, 1),
        'loss_mse'    : total_mse    / max(n_batches, 1),
    }
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Checkpointing
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    args: dict,
    path: str,
    scaler: Optional[GradScaler] = None,
) -> None:
    """Save training state to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        'epoch'      : epoch,
        'val_loss'   : val_loss,
        'args'       : args,
        'model'      : model.state_dict(),
        'optimizer'  : optimizer.state_dict(),
    }
    if scaler is not None:
        payload['scaler'] = scaler.state_dict()
    torch.save(payload, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[GradScaler] = None,
    device: torch.device = torch.device('cpu'),
) -> int:
    """
    Load a checkpoint.  Returns the next epoch to run (= saved_epoch + 1).
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model'])
    if optimizer is not None and 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])
    if scaler is not None and 'scaler' in ckpt:
        scaler.load_state_dict(ckpt['scaler'])
    start_epoch = ckpt.get('epoch', -1) + 1
    print(f"Resumed from '{path}'  (epoch {ckpt.get('epoch')}, val_loss={ckpt.get('val_loss', 'n/a'):.4f})")
    return start_epoch
