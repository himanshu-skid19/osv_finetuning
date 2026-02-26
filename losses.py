"""
Loss functions for OSV fine-tuning.

  1. supcon_loss  — Supervised Contrastive Loss on CLS-token projections.
  2. mse_consistency_loss — MSE between query and aggregated-reference GAP features.
"""

import math

import torch

_LOG_TAU_MIN = math.log(0.01)   # τ_min = 0.01
_LOG_TAU_MAX = math.log(100.0)  # τ_max = 100.0


def supcon_loss(z_hat: torch.Tensor, labels: torch.Tensor, log_tau: torch.Tensor) -> torch.Tensor:
    """
    Supervised Contrastive Loss (SupCon).

    For each anchor i the loss encourages its embedding to be closer to all
    other embeddings from the same writer (positives P(i)) than to all other
    writers (negatives), using a shared learnable temperature.

    Args:
        z_hat   : (N, d')  L2-normalised projected CLS embeddings.
        labels  : (N,)     Integer writer index for each embedding.
        log_tau : scalar   Learnable log-temperature; actual τ = exp(log_tau).

    Returns:
        Scalar loss.
    """
    N = z_hat.shape[0]
    device = z_hat.device

    # Clamp log_tau to [log(0.01), log(100)] before exp to prevent divergence
    tau = log_tau.clamp(_LOG_TAU_MIN, _LOG_TAU_MAX).exp()

    # ── Similarity matrix ────────────────────────────────────────────────────
    sim = torch.matmul(z_hat, z_hat.T) / tau          # (N, N)

    # ── Positive mask (same writer, excluding self) ───────────────────────────
    labels_col = labels.contiguous().view(-1, 1)       # (N, 1)
    mask_pos = (labels_col == labels_col.T).float()    # (N, N)
    eye = torch.eye(N, device=device)
    mask_pos = mask_pos - eye                          # exclude self

    # ── Log-denominator: logsumexp over all k ≠ i ────────────────────────────
    # Mask self with -inf so it is excluded from logsumexp
    sim_no_self = sim.masked_fill(eye.bool(), float('-inf'))
    log_denom = torch.logsumexp(sim_no_self, dim=1, keepdim=True)  # (N, 1)

    # log P(z_p | z_i) for every pair (i, p)
    log_prob = sim - log_denom                         # (N, N)

    # ── Per-anchor loss: mean over positives ──────────────────────────────────
    num_pos = mask_pos.sum(dim=1)                      # (N,)
    per_anchor = -(mask_pos * log_prob).sum(dim=1) / (num_pos + 1e-8)  # (N,)

    # Average over anchors that have at least one positive
    valid = num_pos > 0
    if valid.sum() == 0:
        return z_hat.sum() * 0.0                       # differentiable zero

    return per_anchor[valid].mean()


def mse_consistency_loss(F_q: torch.Tensor, F_r_bar: torch.Tensor) -> torch.Tensor:
    """
    Aggregation Consistency Loss (MSE).

    Measures how well the query's patch-feature GAP vector matches the
    CLS-similarity-weighted mean of the reference patch-feature GAP vectors.

    Args:
        F_q    : (W_b, d)  Query GAP features.
        F_r_bar: (W_b, d)  Aggregated reference GAP features.

    Returns:
        Scalar loss  =  (1/d) · (1/W_b) · ΣΣ (F_q - F_r_bar)²
                     =  ((F_q - F_r_bar)**2).mean()
    """
    return ((F_q - F_r_bar) ** 2).mean()
