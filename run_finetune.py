"""
Stage 2: Fine-tuning a MAE-pretrained ViT for Online Signature Verification.

Usage
-----
    python run_finetune.py

All configuration is in the CONFIGURATION block below.

What this script does
---------------------
1. Loads the MAE-pretrained encoder weights from the specified zip.
2. Builds OSVFinetuner (encoder + projection head + learnable temperatures).
3. Trains episodically on genuine-only GASF signatures:
   - Epochs  0– 4 : encoder frozen; only proj-head, log_tau, tau_agg trained.
   - Epoch   5+   : encoder unfrozen at 10× smaller LR.
   - λ-schedule   : (1.0, 0.5) → (1.0, 0.3) → (1.0, 0.1) at phases 1/2/3.
4. Saves checkpoints and (optionally) logs to W&B.
"""

import io
import json
import math
import os
import random
import sys
import zipfile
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
    freeze_encoder,
    unfreeze_encoder,
    get_encoder_layer_groups,
    unfreeze_encoder_layerwise,
    update_lr,
    get_lambda_weights,
    train_one_epoch,
    validate,
    save_checkpoint,
    load_checkpoint,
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

# Zip containing the pretrained MAE run (must have encoder_weights.pth inside)
PRETRAINED_ZIP = r"/teamspace/studios/this_studio/vit_pretraining/mae_pretrain/run_20260225_081159"

OUTPUT_DIR = r"/teamspace/studios/this_studio/finetuning/finetune_runs/finetune_runs"

# ── Encoder architecture (must match the pretrained checkpoint) ───────────────
IMG_SIZE   = 256
PATCH_SIZE = 32         # patch_size=16 → L = (256/16)^2 = 256 patches
IN_CHANNELS = 1
EMBED_DIM  = 384
NUM_LAYERS = 3
NUM_HEADS  = 3
MLP_DIM    = 1536

# ── Episodic training setup ───────────────────────────────────────────────────
R                  = 4    # reference signatures per writer per episode
WRITERS_PER_BATCH  = 16   # W_b: writers per batch → 16 × 6 = 96 images/batch
PROJ_DIM           = 128  # d': projection head output dimension
TRAIN_RATIO        = 0.8  # fraction of writers used for training
SEED               = 42

# ── Training hyperparameters ──────────────────────────────────────────────────
EPOCHS              = 50
BASE_LR             = 1e-4   # learning rate for projection head, log_tau, tau_agg
ENCODER_LR_FACTOR   = 0.1    # encoder LR = BASE_LR × ENCODER_LR_FACTOR after unfreeze
ENCODER_UNFREEZE_EPOCH = 5   # epoch at which unfreezing begins (0-indexed)
WARMUP_EPOCHS       = 2      # linear warm-up for the head LR

# ── Layer-wise gradual unfreezing ─────────────────────────────────────────────
# If True: unfreeze LAYERWISE_UNFREEZE_RATE layer groups per epoch, top → bottom.
# If False: unfreeze the entire encoder at once at ENCODER_UNFREEZE_EPOCH (original behaviour).
LAYERWISE_UNFREEZE      = True  # set True to enable gradual unfreezing
LAYERWISE_UNFREEZE_RATE = 1      # layer groups to unfreeze per epoch (1 = conservative)
WEIGHT_DECAY        = 1e-4   # raised from 1e-4 to reduce train/val gap
PROJ_DROPOUT        = 0.1    # dropout in projection head (applied after GELU+LayerNorm)
USE_AMP             = True   # mixed-precision (set False if not on CUDA)
NUM_WORKERS         = 0      # 0 on Windows — multiprocessing spawn mode conflicts with numpy

# ── Early stopping ────────────────────────────────────────────────────────────
EARLY_STOPPING_PATIENCE = 9  # stop if val loss does not improve for this many epochs

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FREQ   = 20    # log step metrics every N batches
SAVE_FREQ  = 5     # save a periodic checkpoint every N epochs
USE_WANDB  = True
WANDB_PROJECT = "osv-finetune"
WANDB_TAGS    = ["finetune", "supcon", "gasf", "deepsigndb"]

# ── Resume ────────────────────────────────────────────────────────────────────
RESUME_CHECKPOINT = None   # e.g. r"...\finetune_runs\run_xxx\checkpoint_epoch_010.pth"

# ══════════════════════════════════════════════════════════════════════════════


def load_encoder_from_zip(folder_path: str, device: torch.device) -> ViTEncoder:
    """
    Load encoder_weights.pth from an extracted MAE folder
    and initialize the ViTEncoder.
    """
    import os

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

def build_optimizer(model: OSVFinetuner, base_lr: float, weight_decay: float):
    """
    Build AdamW optimizer with two named parameter groups:
      'head'    — projection head + learnable temperatures (full LR)
      'encoder' — ViT encoder (LR=0 initially; updated at ENCODER_UNFREEZE_EPOCH)
    """
    head_params = (
        list(model.proj_head.parameters())
        + [model.log_tau, model.tau_agg]
    )
    enc_params = list(model.encoder.parameters())

    optimizer = torch.optim.AdamW(
        [
            {'params': head_params, 'lr': base_lr,  'name': 'head'},
            {'params': enc_params,  'lr': 0.0,       'name': 'encoder'},
        ],
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
    )
    return optimizer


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
    timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir    = os.path.join(OUTPUT_DIR, f'run_{timestamp}')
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
        R                    = R,
        writers_per_batch    = WRITERS_PER_BATCH,
        proj_dim             = PROJ_DIM,
        train_ratio          = TRAIN_RATIO,
        seed                 = SEED,
        epochs               = EPOCHS,
        base_lr              = BASE_LR,
        encoder_lr_factor    = ENCODER_LR_FACTOR,
        encoder_unfreeze_epoch      = ENCODER_UNFREEZE_EPOCH,
        layerwise_unfreeze          = LAYERWISE_UNFREEZE,
        layerwise_unfreeze_rate     = LAYERWISE_UNFREEZE_RATE,
        warmup_epochs               = WARMUP_EPOCHS,
        weight_decay                = WEIGHT_DECAY,
        proj_dropout                = PROJ_DROPOUT,
        early_stopping_patience     = EARLY_STOPPING_PATIENCE,
        use_amp                     = USE_AMP,
    )
    with open(os.path.join(run_dir, 'args.json'), 'w') as fp:
        json.dump(args, fp, indent=2)

    # ── W&B ──────────────────────────────────────────────────────────────────
    wandb_run = None
    if USE_WANDB and WANDB_AVAILABLE:
        def _fmt_lr(v):
            """Format a float as e.g. '1e-3' or '1.5e-4'."""
            s = f'{v:.2e}'                        # '1.00e-03'
            mantissa, exp = s.split('e')
            mantissa = mantissa.rstrip('0').rstrip('.')   # '1'
            exp_int  = int(exp)                           # -3
            return f'{mantissa}e{exp_int}'                # '1e-3'

        unfreeze_tag = (
            f'_lw{LAYERWISE_UNFREEZE_RATE}x_from_{ENCODER_UNFREEZE_EPOCH}'
            if LAYERWISE_UNFREEZE else
            f'_unfreeze_{ENCODER_UNFREEZE_EPOCH}'
        )
        run_name = (
            f'finetuning'
            f'_lr_{_fmt_lr(BASE_LR)}'
            f'_enc_lr_{_fmt_lr(BASE_LR * ENCODER_LR_FACTOR)}'
            f'_ps_{PATCH_SIZE}'
            f'_wb_{WRITERS_PER_BATCH}'
            f'_R_{R}'
            f'_d_{PROJ_DIM}'
            f'_wd_{_fmt_lr(WEIGHT_DECAY)}'
            f'_epochs_{EPOCHS}'
            f'{unfreeze_tag}'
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
    model   = OSVFinetuner(
        encoder      = encoder,
        embed_dim    = EMBED_DIM,
        proj_dim     = PROJ_DIM,
        R            = R,
        proj_dropout = PROJ_DROPOUT,
    ).to(device)

    n_total     = sum(p.numel() for p in model.parameters())
    n_enc       = sum(p.numel() for p in model.encoder.parameters())
    n_head      = n_total - n_enc
    print(f"  Params — encoder : {n_enc:,}  |  head+temps : {n_head:,}  |  total : {n_total:,}")
    print(f"  log_tau  init    : {model.log_tau.item():.4f}  (τ = {model.log_tau.exp().item():.4f})")
    print(f"  tau_agg  init    : {model.tau_agg.item():.4f}")

    # ── Encoder freeze + Optimizer ────────────────────────────────────────────
    freeze_encoder(model)
    print(f"  Encoder frozen for epochs 0–{ENCODER_UNFREEZE_EPOCH - 1}")

    optimizer = build_optimizer(model, BASE_LR, WEIGHT_DECAY)
    scaler    = GradScaler() if (USE_AMP and device.type == 'cuda') else None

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

        # ── Encoder unfreezing ────────────────────────────────────────────────
        if LAYERWISE_UNFREEZE:
            if epoch >= ENCODER_UNFREEZE_EPOCH:
                n_groups_total = len(get_encoder_layer_groups(model))
                n_unfrozen = unfreeze_encoder_layerwise(
                    model, epoch, ENCODER_UNFREEZE_EPOCH, LAYERWISE_UNFREEZE_RATE
                )
                print(f"\n  [Epoch {epoch}] Layer-wise unfreeze: "
                      f"{n_unfrozen}/{n_groups_total} groups active  "
                      f"(enc_lr={BASE_LR * ENCODER_LR_FACTOR:.2e})")
                if wandb_run is not None:
                    wandb_run.log({'unfreeze/n_groups_active': n_unfrozen,
                                   'unfreeze/n_groups_total': n_groups_total})
        else:
            if epoch == ENCODER_UNFREEZE_EPOCH:
                unfreeze_encoder(model)
                print(f"\n  [Epoch {epoch}] Encoder unfrozen — "
                      f"LR will be {BASE_LR * ENCODER_LR_FACTOR:.2e}")

        # ── LR update ─────────────────────────────────────────────────────────
        head_lr, enc_lr = update_lr(
            optimizer, epoch, BASE_LR, EPOCHS,
            encoder_lr_factor    = ENCODER_LR_FACTOR,
            encoder_unfreeze_epoch = ENCODER_UNFREEZE_EPOCH,
            warmup_epochs        = WARMUP_EPOCHS,
        )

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
            f"head_lr={head_lr:.2e}  enc_lr={enc_lr:.2e}  "
            f"λ=({lambda1},{lambda2})  "
            f"τ={model.log_tau.exp().item():.4f}  "
            f"τ_agg={model.tau_agg.item():.4f}"
        )

        # ── W&B epoch log ─────────────────────────────────────────────────────
        if wandb_run is not None:
            wandb_run.log({
                'epoch'               : epoch,
                'train/loss'          : train_metrics['loss'],
                'train/loss_supcon'   : train_metrics['loss_supcon'],
                'train/loss_mse'      : train_metrics['loss_mse'],
                'val/loss'            : val_metrics['loss'],
                'val/loss_supcon'     : val_metrics['loss_supcon'],
                'val/loss_mse'        : val_metrics['loss_mse'],
                'lr/head'             : head_lr,
                'lr/encoder'          : enc_lr,
                'lambda2'             : lambda2,
                'tau'                 : model.log_tau.exp().item(),
                'tau_agg'             : model.tau_agg.item(),
            })

        # ── Best model + early stopping counter ──────────────────────────────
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
            print(f"  [Early stopping] No improvement for {no_improve_epochs}/{EARLY_STOPPING_PATIENCE} epochs")

        if wandb_run is not None:
            wandb_run.log({'early_stop/no_improve_epochs': no_improve_epochs})

        # ── Early stopping ────────────────────────────────────────────────────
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

    # Save encoder weights separately (for downstream inference)
    enc_path = os.path.join(run_dir, 'finetuned_encoder.pth')
    torch.save(model.encoder.state_dict(), enc_path)

    # Save full fine-tuned model weights separately (encoder + head + temps)
    head_path = os.path.join(run_dir, 'finetuned_full_weights.pth')
    torch.save({
        'encoder'    : model.encoder.state_dict(),
        'proj_head'  : model.proj_head.state_dict(),
        'log_tau'    : model.log_tau.item(),
        'tau_agg'    : model.tau_agg.item(),
        'args'       : args,
    }, head_path)

    if wandb_run is not None:
        wandb_run.finish()

    print("\n" + "=" * 65)
    print("Fine-tuning complete!")
    print(f"  Best val loss      : {best_val_loss:.4f}")
    print(f"  Finetuned encoder  : {enc_path}")
    print(f"  Full model weights : {head_path}")
    print("=" * 65)


if __name__ == '__main__':
    main()
