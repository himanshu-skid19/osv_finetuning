"""
Episodic Dataset for OSV Fine-tuning.

Design
------
Each item in EpisodicGASFDataset corresponds to ONE writer.
__getitem__(idx) randomly samples R+1 genuine signatures from that writer
without replacement and returns them as a (R+1, C, H, W) tensor together
with the writer's integer index.

A standard DataLoader with batch_size=W_b then yields batches of shape
(W_b, R+1, C, H, W) — one full episodic mini-batch per step.

Writer split
------------
load_and_split_writers() loads the .npz, filters to genuine samples,
and splits writers (not samples) into train/val sets. This ensures
the validation set contains entirely unseen writers.
"""

import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class EpisodicGASFDataset(Dataset):
    """
    Episodic dataset: each item is one writer's episode.

    Args:
        images            : (N, C, H, W) float32 numpy array, already normalised to [-1, 1].
        writer_to_indices : dict mapping writer_id (str) → list of array indices.
        writers           : ordered list of writer_id strings for this split.
        R                 : number of reference signatures per episode.
        augment           : whether to apply light Gaussian noise augmentation.
    """

    def __init__(
        self,
        images: np.ndarray,
        writer_to_indices: Dict[str, List[int]],
        writers: List[str],
        R: int = 5,
        augment: bool = True,
    ):
        self.images = images
        self.writer_to_indices = writer_to_indices
        self.writers = writers
        self.R = R
        self.augment = augment

    def __len__(self) -> int:
        return len(self.writers)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        writer = self.writers[idx]
        indices = self.writer_to_indices[writer]

        # Sample R+1 genuine signatures without replacement
        chosen = random.sample(indices, self.R + 1)

        imgs = []
        for i in chosen:
            img = self.images[i].copy()   # (C, H, W)
            if self.augment:
                img = self._augment(img)
            imgs.append(torch.from_numpy(img))

        # Stack: (R+1, C, H, W)
        return torch.stack(imgs), idx

    @staticmethod
    def _augment(image: np.ndarray) -> np.ndarray:
        """Light Gaussian noise with p=0.3 (mirrors pretraining augmentation)."""
        if random.random() < 0.3:
            noise = np.random.normal(0, 0.02, image.shape).astype(np.float32)
            image = np.clip(image + noise, -1.0, 1.0)
        return image


# ─────────────────────────────────────────────────────────────────────────────
# Data loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def _is_genuine(fname: str) -> bool:
    """Return True if the file name indicates a genuine signature."""
    parts = str(fname).lower().split('_')
    if len(parts) >= 2:
        if parts[1] == 'g':
            return True
        if parts[1] == 's':
            return False
    return 'forgery' not in str(fname).lower() and 'skilled' not in str(fname).lower()


def load_and_split_writers(
    npz_path: str,
    R: int = 5,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> Tuple[EpisodicGASFDataset, EpisodicGASFDataset]:
    """
    Load the GASF .npz, filter to genuine samples, split writers into
    train / validation sets, and return two EpisodicGASFDataset objects.

    The split is **writer-disjoint**: no writer appears in both sets.
    Writers with fewer than R+1 genuine signatures are excluded.

    Args:
        npz_path    : path to the .npz file.
        R           : references per episode (need R+1 genuine per writer).
        train_ratio : fraction of writers used for training.
        seed        : random seed for the writer split.

    Returns:
        train_dataset, val_dataset
    """
    print(f"Loading dataset from {npz_path} ...")
    data = np.load(npz_path, allow_pickle=True)
    images    = data['gasf_data'].astype(np.float32)   # (N, C, H, W)
    file_names = data['file_names']

    # ── Global normalisation to [-1, 1] ──────────────────────────────────────
    img_min, img_max = images.min(), images.max()
    if img_max - img_min > 1e-6:
        images = 2.0 * (images - img_min) / (img_max - img_min) - 1.0
    print(f"  Total samples   : {len(images)}")
    print(f"  Image shape     : {images.shape[1:]}")

    # ── Build writer → genuine indices mapping ────────────────────────────────
    writer_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i, fname in enumerate(file_names):
        if _is_genuine(fname):
            writer_id = str(fname).split('_')[0]
            writer_to_indices[writer_id].append(i)

    # ── Filter writers with enough genuine samples ────────────────────────────
    valid_writers = sorted(
        w for w, idxs in writer_to_indices.items() if len(idxs) >= R + 1
    )
    print(f"  Total writers   : {len(writer_to_indices)}")
    print(f"  Usable writers  : {len(valid_writers)}  (>= {R+1} genuine each)")

    # ── Writer-level train / val split ────────────────────────────────────────
    rng = np.random.RandomState(seed)
    writer_arr = np.array(valid_writers)
    rng.shuffle(writer_arr)
    n_train = int(len(writer_arr) * train_ratio)
    train_writers = list(writer_arr[:n_train])
    val_writers   = list(writer_arr[n_train:])
    print(f"  Train writers   : {len(train_writers)}")
    print(f"  Val writers     : {len(val_writers)}")

    train_ds = EpisodicGASFDataset(images, writer_to_indices, train_writers, R, augment=True)
    val_ds   = EpisodicGASFDataset(images, writer_to_indices, val_writers,   R, augment=False)

    return train_ds, val_ds


def worker_init_fn(worker_id: int) -> None:
    """Ensure each DataLoader worker has an independent random state."""
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def make_loaders(
    train_ds: EpisodicGASFDataset,
    val_ds: EpisodicGASFDataset,
    writers_per_batch: int = 16,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    """
    Wrap datasets in DataLoaders.

    Each batch contains `writers_per_batch` writers × (R+1) signatures.
    The DataLoader's batch_size equals writers_per_batch (W_b).
    """
    train_loader = DataLoader(
        train_ds,
        batch_size=writers_per_batch,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=writers_per_batch,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=worker_init_fn,
    )
    return train_loader, val_loader
