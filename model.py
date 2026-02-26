"""
OSV Fine-tuning Model.

Components:
  ProjectionHead  — g_φ: ℝ^d → ℝ^{d'}, L2-normalised output.
  OSVFinetuner    — wraps the pretrained ViTEncoder and adds:
                      • projection head
                      • learnable temperature τ  (log-scale, init = log 0.07)
                      • learnable aggregation temperature τ_agg (init = 1.0)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses import supcon_loss, mse_consistency_loss


class ProjectionHead(nn.Module):
    """
    Two-layer MLP projection head g_φ  (LayerNorm variant, original).

    g_φ(z) = L2-norm( W₂ · Dropout( GELU( LayerNorm( W₁z + b₁ ) ) ) + b₂ )

    hidden dim = in_dim (i.e. 384→384→128 for ViT-S).
    The output is always L2-normalised (unit sphere).
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, in_dim)
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(in_dim, out_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (..., in_dim) → (..., out_dim) normalised
        z = self.fc1(z)
        z = F.gelu(z)
        z = self.norm(z)
        z = self.drop(z)
        z = self.fc2(z)
        return F.normalize(z, dim=-1)


class BNProjectionHead(nn.Module):
    """
    Two-layer MLP projection head g_φ  (BatchNorm + ReLU variant, SimCLR-style).

    g_φ(z) = L2-norm( W₂ · ReLU( BN( W₁z ) ) )

    Uses a bottleneck hidden dim (e.g. 256) rather than keeping the full
    encoder width, giving a 384→256→128 funnel for ViT-S.  BatchNorm1d
    replaces LayerNorm — it normalises over the batch dimension, which
    acts as an implicit regulariser without needing explicit dropout.
    No bias in fc1 (redundant with BN's learned shift β).
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.bn  = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (N, in_dim) → (N, out_dim) normalised
        z = self.fc1(z)
        z = self.bn(z)
        z = F.relu(z, inplace=True)
        z = self.fc2(z)
        return F.normalize(z, dim=-1)


class OSVFinetuner(nn.Module):
    """
    One-class metric learning model for Online Signature Verification.

    During training every forward pass receives a full episodic batch:
      episode_images : (W_b, R+1, C, H, W)  — all genuine, first is query
      writer_labels  : (W_b,)                — integer writer index per row

    Returns:
      loss_supcon : Supervised Contrastive Loss on CLS projections.
      loss_mse    : Aggregation Consistency Loss on GAP patch features.
    """

    def __init__(
        self,
        encoder: nn.Module,
        embed_dim: int = 768,
        proj_dim: int = 128,
        R: int = 5,
        proj_dropout: float = 0.1,
        head_type: str = 'ln',
        proj_hidden_dim: int = 256,
    ):
        """
        Args:
            head_type       : 'ln' → ProjectionHead   (LayerNorm+GELU, hidden=embed_dim)
                              'bn' → BNProjectionHead  (BatchNorm+ReLU, hidden=proj_hidden_dim)
            proj_hidden_dim : Hidden dim for BNProjectionHead (ignored when head_type='ln').
        """
        super().__init__()
        self.encoder = encoder
        if head_type == 'bn':
            self.proj_head = BNProjectionHead(embed_dim, proj_hidden_dim, proj_dim)
        else:
            self.proj_head = ProjectionHead(embed_dim, proj_dim, dropout=proj_dropout)

        # Learnable log-temperature for SupCon (τ = exp(log_tau), init = 0.07)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.07)))

        # Learnable aggregation temperature (init = 1.0, kept positive via abs)
        self.tau_agg = nn.Parameter(torch.tensor(1.0))

        self.R = R

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _encode(self, x: torch.Tensor):
        """
        Args:
            x : (N, C, H, W)
        Returns:
            z_cls     : (N, d)    — CLS token
            Z_patches : (N, L, d) — patch tokens
        """
        tokens = self.encoder(x, return_all_tokens=True)  # (N, L+1, d)
        return tokens[:, 0], tokens[:, 1:]

    def _aggregate(
        self,
        z_q_hat: torch.Tensor,   # (W_b, d')
        z_r_hats: torch.Tensor,  # (W_b, R, d')
        Z_q: torch.Tensor,       # (W_b, L, d)
        Z_refs: torch.Tensor,    # (W_b, R, L, d)
        R: int,
    ):
        """
        CLS-similarity-weighted mean of reference patch sequences,
        then GAP for both query and aggregated reference.

        Returns:
            F_q    : (W_b, d)
            F_r_bar: (W_b, d)
        """
        tau_agg = self.tau_agg.abs().clamp(min=1e-4)

        # Scalar similarity: z_q · z_ri / τ_agg
        # z_q_hat unsqueeze → (W_b, 1, d') broadcast over R
        s = (z_q_hat.unsqueeze(1) * z_r_hats).sum(-1) / tau_agg  # (W_b, R)

        # Standard softmax for R ≤ 10; top-k softmax for R > 10
        if R > 10:
            k = R // 2
            _, topk_idx = s.topk(k, dim=-1)
            mask = torch.ones_like(s, dtype=torch.bool)
            mask.scatter_(1, topk_idx, False)
            s = s.masked_fill(mask, float('-inf'))

        alpha = F.softmax(s, dim=-1)  # (W_b, R)

        # Weighted mean of reference patch sequences
        # alpha: (W_b, R) → (W_b, R, 1, 1) for broadcasting over (L, d)
        Z_r_bar = (alpha.unsqueeze(-1).unsqueeze(-1) * Z_refs).sum(dim=1)  # (W_b, L, d)

        # Global Average Pooling over patch positions
        F_q     = Z_q.mean(dim=1)      # (W_b, d)
        F_r_bar = Z_r_bar.mean(dim=1)  # (W_b, d)

        return F_q, F_r_bar

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        episode_images: torch.Tensor,  # (W_b, R+1, C, H, W)
        writer_labels: torch.Tensor,   # (W_b,)
    ):
        W_b, Rp1, C, H, W_img = episode_images.shape
        R = Rp1 - 1
        d = self.encoder.embed_dim

        # ── Encode all images in the episode ──────────────────────────
        flat = episode_images.view(W_b * Rp1, C, H, W_img)
        z_cls_flat, Z_pat_flat = self._encode(flat)        # (N, d), (N, L, d)
        L = Z_pat_flat.shape[1]

        # ── Project all CLS tokens ────────────────────────────────────
        z_hat_flat = self.proj_head(z_cls_flat)            # (N, d')

        # ── Loss 1: Supervised Contrastive on CLS projections ────────
        # Each of the W_b writers contributes R+1 embeddings;
        # all embeddings from the same writer are positives for each other.
        supcon_labels = (
            writer_labels.unsqueeze(1)
            .expand(-1, Rp1)
            .reshape(-1)
        )  # (N,)
        loss_supcon = supcon_loss(z_hat_flat, supcon_labels, self.log_tau)

        # ── Reshape for aggregation ───────────────────────────────────
        z_hat   = z_hat_flat.view(W_b, Rp1, -1)       # (W_b, Rp1, d')
        Z_patch = Z_pat_flat.view(W_b, Rp1, L, d)     # (W_b, Rp1, L, d)

        # First sample per writer = query; remaining R = references
        z_q_hat  = z_hat[:, 0, :]       # (W_b, d')
        z_r_hats = z_hat[:, 1:, :]      # (W_b, R, d')
        Z_q      = Z_patch[:, 0, :, :]  # (W_b, L, d)
        Z_refs   = Z_patch[:, 1:, :, :] # (W_b, R, L, d)

        # ── Loss 2: MSE consistency on patch GAP features ─────────────
        F_q, F_r_bar = self._aggregate(z_q_hat, z_r_hats, Z_q, Z_refs, R)
        loss_mse = mse_consistency_loss(F_q, F_r_bar)

        return loss_supcon, loss_mse
