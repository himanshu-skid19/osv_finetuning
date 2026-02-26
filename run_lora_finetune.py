"""
Stage 2 (LoRA variant): Fine-tuning a MAE-pretrained ViT for Online Signature
Verification using Low-Rank Adaptation.

Usage
-----
    python run_lora_finetune.py

All configuration is in the CONFIGURATION block below.

What this script does
---------------------
1. Loads the MAE-pretrained encoder weights.
2. Injects LoRA adapters into qkv / proj of every attention block.
3. Freezes all non-LoRA encoder parameters permanently.
4. Builds OSVFinetuner (encoder + projection head + learnable temperatures).
5. Trains with two optimizer groups: 'head' (BASE_LR) and 'lora' (LORA_LR).
6. Both groups follow cosine-with-warmup LR schedule from epoch 0.
7. Saves full checkpoints + a tiny lora_weights.pth (A/B matrices only).

Key differences from run_finetune.py
--------------------------------------
  - Encoder params trained : Only LoRA A/B matrices (from epoch 0)
  - Staged unfreezing      : None — LoRA trains immediately
  - Optimizer groups       : 'head' + 'lora'  (no 'encoder' group)
  - Extra checkpoint       : lora_weights.pth  (~200 KB vs full checkpoint)
"""

import json
import math
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
from torch.cuda.amp import GradScaler

# ── Make local modules importable when run from any directory ─────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vit     import ViTEncoder
from model   import OSVFinetuner
from dataset import load_and_split_writers, make_loaders
from train   import (
    get_lambda_weights,
    train_one_epoch,
    validate,
    save_checkpoint,
    load_checkpoint,
)
from lora import (
    inject_lora,
    freeze_non_lora,
    get_lora_params,
    count_lora_params,
    save_lora_weights,
)

# Optional wandb
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — edit these fields as needed
# ══════════════════════════════════════════════════════════════════════════════

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH = r"/teamspace/studios/this_studio/deepsigndb_asymmetric_gasf.npz"

# Folder containing the pretrained MAE run (must have encoder_weights.pth inside)
PRETRAINED_ZIP = r"/teamspace/studios/this_studio/vit_pretraining/mae_pretrain/run_20260225_081159"

OUTPUT_DIR = r"/teamspace/studios/this_studio/finetuning/finetune_runs/lora_runs"

# ── Encoder architecture (must match the pretrained checkpoint) ───────────────
IMG_SIZE    = 256
PATCH_SIZE  = 32
IN_CHANNELS = 1
EMBED_DIM   = 384
NUM_LAYERS  = 3
NUM_HEADS   = 3
MLP_DIM     = 1536

# ── LoRA configuration ────────────────────────────────────────────────────────
LORA_RANK           = 16
LORA_ALPHA          = 32                   # scaling = alpha / rank = 2.0
# Valid targets:  attention → 'qkv', 'proj'
#                 MLP       → 'fc1', 'fc2'
# Attn-only  (baseline):   {'qkv', 'proj'}
# Full MLP+attn (richer):  {'qkv', 'proj', 'fc1', 'fc2'}
LORA_TARGET_MODULES = {'qkv', 'proj', 'fc1', 'fc2'}
LORA_LR             = 1e-3                 # LoRA matrices train faster than head

# ── Episodic training setup ───────────────────────────────────────────────────
R                  = 4    # reference signatures per writer per episode
WRITERS_PER_BATCH  = 16   # W_b: writers per batch → 16 × 5 = 80 images/batch
PROJ_DIM           = 128  # d': projection head output dimension
# 'ln' → original (embed_dim→embed_dim→128, LayerNorm+GELU+Dropout)
# 'bn' → SimCLR-style (embed_dim→PROJ_HIDDEN_DIM→128, BatchNorm+ReLU)
PROJ_HEAD_TYPE     = 'bn'
PROJ_HIDDEN_DIM    = 256  # hidden dim for 'bn' head only
TRAIN_RATIO        = 0.8
SEED               = 42

# ── Training hyperparameters ──────────────────────────────────────────────────
EPOCHS       = 50
BASE_LR      = 1e-4      # learning rate for projection head, log_tau, tau_agg
WARMUP_EPOCHS = 2        # linear warm-up for both groups
WEIGHT_DECAY  = 1e-4
PROJ_DROPOUT  = 0.1
USE_AMP       = True
NUM_WORKERS   = 0

# ── Early stopping ────────────────────────────────────────────────────────────
EARLY_STOPPING_PATIENCE = 9

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FREQ      = 20
SAVE_FREQ     = 5
USE_WANDB     = True
WANDB_PROJECT = "osv-finetune"
WANDB_TAGS    = ["lora", "finetune", "supcon", "gasf", "deepsigndb"]

# ── Resume ────────────────────────────────────────────────────────────────────
RESUME_CHECKPOINT = None   # e.g. r"...\lora_runs\run_xxx\checkpoint_epoch_010.pth"

# ══════════════════════════════════════════════════════════════════════════════


def load_encoder_from_zip(folder_path: str, device: torch.device) -> ViTEncoder:
    """Load encoder_weights.pth from an extracted MAE folder."""
    weight_path = os.path.join(folder_path, "encoder_weights.pth")
    print(f"Loading pretrained encoder from:\n  {weight_path}")

    state_dict = torch.load(weight_path, map_location=device)

    encoder = ViTEncoder(
        img_size=IMG_SIZE,
        patch_size=PATCH_SIZE,
        in_channels=IN_CHANNELS,
        embed_dim=EMBED_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        mlp_dim=MLP_DIM,
    )

    missing, unexpected = encoder.load_state_dict(state_dict, strict=True)
    if missing:
        print(f"  WARNING: missing keys: {missing}")
    if unexpected:
        print(f"  WARNING: unexpected keys: {unexpected}")
    print("  Encoder weights loaded successfully.")
    return encoder


def build_lora_optimizer(
    model: OSVFinetuner,
    lora_params: list,
    base_lr: float,
    lora_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """
    Build AdamW optimizer with two named parameter groups:
      'head' — projection head + learnable temperatures (BASE_LR)
      'lora' — LoRA A/B matrices                       (LORA_LR)
    """
    head_params = (
        list(model.proj_head.parameters())
        + [model.log_tau, model.tau_agg]
    )
    optimizer = torch.optim.AdamW(
        [
            {'params': head_params,  'lr': base_lr, 'name': 'head'},
            {'params': lora_params,  'lr': lora_lr, 'name': 'lora'},
        ],
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
    )
    return optimizer


def _cosine_warmup_factor(epoch: int, total_epochs: int, warmup_epochs: int) -> float:
    """Cosine-with-linear-warmup schedule factor in [0, 1]."""
    if epoch < warmup_epochs:
        return (epoch + 1) / max(warmup_epochs, 1)
    progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def update_lora_lr(
    optimizer: torch.optim.Optimizer,
    epoch: int,
) -> tuple:
    """
    Apply cosine-with-warmup factor to both 'head' and 'lora' groups,
    scaled by their respective base LRs (BASE_LR and LORA_LR).

    Returns:
        (head_lr, lora_lr) — the actual LRs set this epoch.
    """
    factor = _cosine_warmup_factor(epoch, EPOCHS, WARMUP_EPOCHS)
    head_lr_val = BASE_LR * factor
    lora_lr_val = LORA_LR * factor

    for pg in optimizer.param_groups:
        if pg.get('name') == 'lora':
            pg['lr'] = lora_lr_val
        else:
            pg['lr'] = head_lr_val

    return head_lr_val, lora_lr_val


def main():
    # ── Reproducibility ───────────────────────────────────────────────────────
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")
    if torch.cuda.is_available():
        print(f"GPU    : {torch.cuda.get_device_name(0)}")

    # ── Output directory ──────────────────────────────────────────────────────
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir   = os.path.join(OUTPUT_DIR, f'run_{timestamp}')
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run dir: {run_dir}")

    # ── Save config ───────────────────────────────────────────────────────────
    args = dict(
        data_path            = DATA_PATH,
        pretrained_zip       = PRETRAINED_ZIP,
        img_size             = IMG_SIZE,
        patch_size           = PATCH_SIZE,
        in_channels          = IN_CHANNELS,
        embed_dim            = EMBED_DIM,
        num_layers           = NUM_LAYERS,
        num_heads            = NUM_HEADS,
        mlp_dim              = MLP_DIM,
        lora_rank            = LORA_RANK,
        lora_alpha           = LORA_ALPHA,
        lora_target_modules  = sorted(LORA_TARGET_MODULES),
        lora_lr              = LORA_LR,
        R                    = R,
        writers_per_batch    = WRITERS_PER_BATCH,
        proj_dim             = PROJ_DIM,
        proj_head_type       = PROJ_HEAD_TYPE,
        proj_hidden_dim      = PROJ_HIDDEN_DIM,
        train_ratio          = TRAIN_RATIO,
        seed                 = SEED,
        epochs               = EPOCHS,
        base_lr              = BASE_LR,
        warmup_epochs        = WARMUP_EPOCHS,
        weight_decay         = WEIGHT_DECAY,
        proj_dropout         = PROJ_DROPOUT,
        early_stopping_patience = EARLY_STOPPING_PATIENCE,
        use_amp              = USE_AMP,
    )
    with open(os.path.join(run_dir, 'args.json'), 'w') as fp:
        json.dump(args, fp, indent=2)

    # ── W&B ──────────────────────────────────────────────────────────────────
    wandb_run = None
    if USE_WANDB and WANDB_AVAILABLE:
        def _fmt_lr(v):
            s = f'{v:.2e}'
            mantissa, exp = s.split('e')
            mantissa = mantissa.rstrip('0').rstrip('.')
            return f'{mantissa}e{int(exp)}'

        modules_tag = '+'.join(sorted(LORA_TARGET_MODULES))
        run_name = (
            f'lora'
            f'_r{LORA_RANK}'
            f'_a{LORA_ALPHA}'
            f'_{modules_tag}'
            f'_lr{_fmt_lr(BASE_LR)}'
            f'_lora_lr{_fmt_lr(LORA_LR)}'
            f'_e{EPOCHS}'
        )

        wandb_run = wandb.init(
            project = WANDB_PROJECT,
            name    = run_name,
            tags    = WANDB_TAGS,
            config  = args,
        )
        print(f"W&B run: {wandb_run.url}")
    elif USE_WANDB and not WANDB_AVAILABLE:
        print("W&B requested but not installed — continuing without it.")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("\n── Loading data ──────────────────────────────────────────")
    train_ds, val_ds = load_and_split_writers(
        DATA_PATH, R=R, train_ratio=TRAIN_RATIO, seed=SEED,
    )
    train_loader, val_loader = make_loaders(
        train_ds, val_ds,
        writers_per_batch=WRITERS_PER_BATCH,
        num_workers=NUM_WORKERS,
    )
    print(f"  Train batches/epoch : {len(train_loader)}")
    print(f"  Val   batches/epoch : {len(val_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    print("\n── Building model ────────────────────────────────────────")
    encoder = load_encoder_from_zip(PRETRAINED_ZIP, device)

    # Inject LoRA adapters and freeze everything else
    inject_lora(encoder, rank=LORA_RANK, alpha=LORA_ALPHA,
                target_modules=LORA_TARGET_MODULES)
    freeze_non_lora(encoder)

    lora_counts = count_lora_params(encoder)
    print(f"  Encoder params — "
          f"lora (trainable): {lora_counts['lora']:,}  |  "
          f"frozen: {lora_counts['frozen']:,}  |  "
          f"total: {lora_counts['total']:,}")
    print(f"  LoRA config: rank={LORA_RANK}, alpha={LORA_ALPHA}, "
          f"scale={LORA_ALPHA/LORA_RANK:.2f}, "
          f"targets={sorted(LORA_TARGET_MODULES)}")

    model = OSVFinetuner(
        encoder          = encoder,
        embed_dim        = EMBED_DIM,
        proj_dim         = PROJ_DIM,
        R                = R,
        proj_dropout     = PROJ_DROPOUT,
        head_type        = PROJ_HEAD_TYPE,
        proj_hidden_dim  = PROJ_HIDDEN_DIM,
    ).to(device)

    n_head = (
        sum(p.numel() for p in model.proj_head.parameters())
        + model.log_tau.numel()
        + model.tau_agg.numel()
    )
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Head + temps params : {n_head:,}")
    print(f"  Total trainable     : {n_trainable:,}")
    print(f"  log_tau init        : {model.log_tau.item():.4f}  "
          f"(τ = {model.log_tau.exp().item():.4f})")
    print(f"  tau_agg init        : {model.tau_agg.item():.4f}")

    # ── Optimizer + scaler ────────────────────────────────────────────────────
    lora_params = get_lora_params(encoder)
    optimizer   = build_lora_optimizer(model, lora_params, BASE_LR, LORA_LR, WEIGHT_DECAY)
    scaler      = GradScaler() if (USE_AMP and device.type == 'cuda') else None

    # ── Optional resume ───────────────────────────────────────────────────────
    start_epoch = 0
    best_val_loss = float('inf')
    no_improve_epochs = 0
    if RESUME_CHECKPOINT is not None and os.path.isfile(RESUME_CHECKPOINT):
        start_epoch = load_checkpoint(RESUME_CHECKPOINT, model, optimizer, scaler, device)

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"\n── Training  (epochs {start_epoch}–{EPOCHS - 1}) ─────────────────")
    global_step = 0

    for epoch in range(start_epoch, EPOCHS):

        # ── LR update ─────────────────────────────────────────────────────────
        head_lr, lora_lr = update_lora_lr(optimizer, epoch)

        lambda1, lambda2 = get_lambda_weights(epoch)

        # ── Train ─────────────────────────────────────────────────────────────
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, epoch, device,
            scaler=scaler, log_freq=LOG_FREQ,
            wandb_run=wandb_run, global_step=global_step,
        )
        global_step = train_metrics['global_step']

        # ── Validate ──────────────────────────────────────────────────────────
        val_metrics = validate(model, val_loader, epoch, device)

        # ── Console log ───────────────────────────────────────────────────────
        print(
            f"Epoch {epoch:03d}  "
            f"train_loss={train_metrics['loss']:.4f} "
            f"(sc={train_metrics['loss_supcon']:.4f} mse={train_metrics['loss_mse']:.4f})  "
            f"val_loss={val_metrics['loss']:.4f} "
            f"(sc={val_metrics['loss_supcon']:.4f} mse={val_metrics['loss_mse']:.4f})  "
            f"head_lr={head_lr:.2e}  lora_lr={lora_lr:.2e}  "
            f"λ=({lambda1},{lambda2})  "
            f"τ={model.log_tau.exp().item():.4f}  "
            f"τ_agg={model.tau_agg.item():.4f}"
        )

        # ── W&B epoch log ─────────────────────────────────────────────────────
        if wandb_run is not None:
            wandb_run.log({
                'epoch'             : epoch,
                'train/loss'        : train_metrics['loss'],
                'train/loss_supcon' : train_metrics['loss_supcon'],
                'train/loss_mse'    : train_metrics['loss_mse'],
                'val/loss'          : val_metrics['loss'],
                'val/loss_supcon'   : val_metrics['loss_supcon'],
                'val/loss_mse'      : val_metrics['loss_mse'],
                'lr/head'           : head_lr,
                'lr/lora'           : lora_lr,
                'lambda2'           : lambda2,
                'tau'               : model.log_tau.exp().item(),
                'tau_agg'           : model.tau_agg.item(),
            })

        # ── Best model + early stopping ───────────────────────────────────────
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            no_improve_epochs = 0
            save_checkpoint(
                model, optimizer, epoch, best_val_loss, args,
                os.path.join(run_dir, 'best_model.pth'),
                scaler=scaler,
            )
            if wandb_run is not None:
                wandb_run.summary['best_val_loss'] = best_val_loss
                wandb_run.summary['best_epoch']    = epoch
        else:
            no_improve_epochs += 1
            print(f"  [Early stopping] No improvement for "
                  f"{no_improve_epochs}/{EARLY_STOPPING_PATIENCE} epochs")

        if wandb_run is not None:
            wandb_run.log({'early_stop/no_improve_epochs': no_improve_epochs})

        if no_improve_epochs >= EARLY_STOPPING_PATIENCE:
            print(f"\n  [Early stopping] Triggered after epoch {epoch} "
                  f"({EARLY_STOPPING_PATIENCE} epochs without improvement). Stopping.")
            break

        # ── Periodic checkpoint ───────────────────────────────────────────────
        if (epoch + 1) % SAVE_FREQ == 0:
            save_checkpoint(
                model, optimizer, epoch, val_metrics['loss'], args,
                os.path.join(run_dir, f'checkpoint_epoch_{epoch:03d}.pth'),
                scaler=scaler,
            )

    # ── Final checkpoint ──────────────────────────────────────────────────────
    save_checkpoint(
        model, optimizer, epoch, val_metrics['loss'], args,
        os.path.join(run_dir, 'final_model.pth'),
        scaler=scaler,
    )

    # Save tiny LoRA-only checkpoint (A/B matrices, ~200 KB)
    lora_path = os.path.join(run_dir, 'lora_weights.pth')
    save_lora_weights(encoder, lora_path)

    # Save full fine-tuned model weights (encoder with LoRA merged + head + temps)
    head_path = os.path.join(run_dir, 'finetuned_full_weights.pth')
    torch.save({
        'encoder'   : model.encoder.state_dict(),
        'proj_head' : model.proj_head.state_dict(),
        'log_tau'   : model.log_tau.item(),
        'tau_agg'   : model.tau_agg.item(),
        'args'      : args,
    }, head_path)

    if wandb_run is not None:
        wandb_run.finish()

    print("\n" + "=" * 65)
    print("LoRA fine-tuning complete!")
    print(f"  Best val loss      : {best_val_loss:.4f}")
    print(f"  LoRA weights       : {lora_path}")
    print(f"  Full model weights : {head_path}")
    print("=" * 65)


if __name__ == '__main__':
    main()
