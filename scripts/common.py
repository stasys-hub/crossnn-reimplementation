"""Shared constants, paths and helpers for the crossNN pipeline.

Every script imports from here so the training setup stays in one place and
all models share the same stratified CV folds (fixed seed -> identical folds).
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import StratifiedKFold

DATA_PATH = Path("Data/Capper_et_al.h5")
BIN_PATH = Path("Data/binarized.h5")
RESULTS_DIR = Path("docs/results")
FIGURES_DIR = Path("docs/figures")

BINARIZATION_THRESHOLD = 0.6
N_FOLDS = 5
SEED = 42
K_FEATURES = 10_000
N_CLASSES = 91

# crossNN training hyperparameters (Yuan et al., Nat. Cancer 2025)
MASK_RATE = 0.9975
N_EPOCHS = 1_000
LEARNING_RATE = 1e-3

MODELS = {
    "crossnn": "crossNN (linear, no bias, 99.75% masking, binarized)",
    "crossnn_beta": "crossNN (linear, no bias, 99.75% masking, raw beta)",
    "random_forest": "RandomForest (500 trees, chi2 top-10k, binarized)",
    "gaussian_nb": "GaussianNB (raw beta, F-score top-10k)",
    "bernoulli_nb": "BernoulliNB (binarized, chi2 top-10k)",
}


def binarize(beta: np.ndarray, threshold: float = BINARIZATION_THRESHOLD) -> np.ndarray:
    """Encode beta values as +1 (methylated), -1 (unmethylated), 0 (missing)."""
    out = np.zeros(beta.shape, dtype=np.int8)
    out[beta > threshold] = 1
    out[(beta <= threshold) & ~np.isnan(beta)] = -1
    return out


def informative_mask(meth_count: np.ndarray, n_samples: int) -> np.ndarray:
    """Probes that are neither always methylated nor always unmethylated."""
    return (meth_count > 0) & (meth_count < n_samples)


def load_classes() -> tuple[np.ndarray, np.ndarray]:
    """Return (class names, per-sample class index) for the reference set."""
    with h5py.File(DATA_PATH, "r") as f:
        dx = f["Dx"][:].astype(str)
    classes, y = np.unique(dx, return_inverse=True)
    return classes, y


def cv_splits(y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shared stratified 5-fold splits (fixed seed -> identical for all models)."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return [(train, test) for train, test in skf.split(np.zeros(len(y)), y)]
