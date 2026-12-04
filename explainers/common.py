"""Common data loading, ranking metrics, and plotting utilities.

Imports Fico.py directly without modifying the baseline preprocessing,
train/test partition, target encoding, or fitted HistGradientBoostingClassifier.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable

# Ensure writable matplotlib cache directory before importing matplotlib
if "MPLCONFIGDIR" not in os.environ:
    mpl_dir = Path("/tmp/matplotlib_heloc_xai")
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.model_selection import StratifiedShuffleSplit

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
REPORT_DIR = ROOT_DIR / "report"

for _d in (
    RESULTS_DIR / "sanity_checks",
    RESULTS_DIR / "faithfulness",
    RESULTS_DIR / "stability",
    RESULTS_DIR / "agreement",
    FIGURES_DIR,
    REPORT_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)


def load_project():
    """Import Fico.py safely from project root and return key objects."""
    prev_cwd = os.getcwd()
    try:
        os.chdir(ROOT_DIR)
        if str(ROOT_DIR) not in sys.path:
            sys.path.insert(0, str(ROOT_DIR))
        import Fico  # noqa: E402
    finally:
        os.chdir(prev_cwd)
    return Fico


def stratified_sample_indices(
    y: pd.Series | np.ndarray, n_samples: int, seed: int = 42
) -> np.ndarray:
    """Return deterministic stratified sample indices without replacement."""
    y_arr = np.asarray(y)
    if n_samples >= len(y_arr):
        return np.arange(len(y_arr))
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_samples, random_state=seed)
    idx, _ = next(sss.split(np.zeros(len(y_arr)), y_arr))
    return np.sort(idx)


def kendall_tau(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Compute Kendall's tau-b rank correlation between two importance vectors."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return 0.0
    tau, _ = kendalltau(a, b)
    return 0.0 if np.isnan(tau) else float(tau)


def spearman_rho(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Compute Spearman rank correlation between two importance vectors."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return 0.0
    rho, _ = spearmanr(a, b)
    return 0.0 if np.isnan(rho) else float(rho)


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return indices of top-k features sorted descending (deterministic tie-break)."""
    s = np.asarray(scores, dtype=float)
    # Use negative scores with stable mergesort for deterministic ordering
    return np.argsort(-s, kind="mergesort")[:k]


def top_k_agreement(scores_a: np.ndarray, scores_b: np.ndarray, k: int) -> float:
    """Fraction of top-k features shared between two importance vectors."""
    top_a = set(top_k_indices(scores_a, k).tolist())
    top_b = set(top_k_indices(scores_b, k).tolist())
    return len(top_a & top_b) / float(k)


def cosine_sim(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Cosine similarity between two attribution vectors."""
    a = np.asarray(vec_a, dtype=float)
    b = np.asarray(vec_b, dtype=float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_rank_array(scores: np.ndarray) -> np.ndarray:
    """Convert importance scores to 1-based ranks (1 = highest importance)."""
    order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def set_plot_style() -> None:
    """Apply clean publication-quality matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def summarize_metrics(values: Iterable[float]) -> tuple[float, float]:
    """Return (mean, sample_std) for an iterable of numeric values."""
    arr = np.asarray(list(values), dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    ddof = 1 if len(arr) > 1 else 0
    return float(np.mean(arr)), float(np.std(arr, ddof=ddof))

