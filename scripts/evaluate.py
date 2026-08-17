"""Evaluate crossNN and the classical baselines on the shared CV folds.

Loads per-fold test probabilities produced by train_crossnn.py and
train_baselines.py, then reports accuracy (per fold + pooled), macro-F1,
multiclass Brier score, expected calibration error (ECE), reliability
curves, confidence-vs-accuracy curves and confusion matrices per model.

Usage:
    uv run python -m scripts.evaluate
"""

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from scripts.common import FIGURES_DIR, MODELS, N_CLASSES, RESULTS_DIR

CAL_BINS = 15

RESULT_SOURCES = {
    "crossnn": (RESULTS_DIR / "crossnn", "probas"),
    "crossnn_beta": (RESULTS_DIR / "crossnn_beta", "probas"),
    "random_forest": (RESULTS_DIR / "baselines", "probas_rf"),
    "gaussian_nb": (RESULTS_DIR / "baselines", "probas_gnb"),
    "bernoulli_nb": (RESULTS_DIR / "baselines", "probas_bnb"),
}


def load_results() -> dict:
    out = {}
    for name, (dirpath, key) in RESULT_SOURCES.items():
        if not (dirpath / "fold0.npz").exists():
            print(f"  (skipping {name}: no results in {dirpath})")
            continue
        probas, y_test, fold_accs = [], [], []
        for fold in range(5):
            f = dirpath / f"fold{fold}.npz"
            if not f.exists():
                raise SystemExit(f"missing {f} - run the training scripts first")
            data = np.load(f)
            probas.append(data[key])
            y_test.append(data["y_test"])
            acc_key = "acc" if key == "probas" else f"acc_{key.split('_')[1]}"
            fold_accs.append(float(data[acc_key]))
        out[name] = {
            "probas": np.concatenate(probas),
            "y_test": np.concatenate(y_test),
            "fold_accs": fold_accs,
        }
    return out


def calibration_metrics(y: np.ndarray, proba: np.ndarray, n_bins: int = CAL_BINS):
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(float)
    qs = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
    qs[0] -= 1e-9
    qs[-1] += 1e-9
    bin_conf, bin_acc, bin_frac = [], [], []
    ece = 0.0
    for a, b in itertools.pairwise(qs):
        m = (conf > a) & (conf <= b)
        if m.sum() == 0:
            continue
        bin_conf.append(conf[m].mean())
        bin_acc.append(correct[m].mean())
        bin_frac.append(m.sum() / len(conf))
        ece += bin_frac[-1] * abs(bin_conf[-1] - bin_acc[-1])
    return np.array(bin_conf), np.array(bin_acc), np.array(bin_frac), ece


def brier_multiclass(y: np.ndarray, proba: np.ndarray) -> float:
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean((onehot - proba) ** 2))


def plot_reliability(metrics: dict, outdir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for ax, (name, (bc, ba)) in zip(axes.ravel(), metrics.items()):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        ax.plot(bc, ba, "o-", ms=4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(name)
        ax.set_xlabel("confidence (max predicted probability)")
        ax.set_ylabel("accuracy")
        ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "calibration_reliability.png", dpi=150)
    plt.close(fig)


def plot_confidence_accuracy(metrics: dict, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (bc, ba) in metrics.items():
        ax.plot(bc, ba, "o-", ms=4, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("confidence (max predicted probability)")
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy vs confidence (quantile bins)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "confidence_accuracy.png", dpi=150)
    plt.close(fig)


def plot_confusion(results: dict, outdir: Path) -> None:
    for name, r in results.items():
        cm = confusion_matrix(r["y_test"], r["probas"].argmax(1),
                              labels=np.arange(N_CLASSES))
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(np.log1p(cm), cmap="viridis")
        ax.set_title(f"{name} - pooled confusion matrix (log counts)")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(outdir / f"confusion_{name}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    results = load_results()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summary = {"models": {}}
    metrics = {}
    for name, r in results.items():
        y, proba = r["y_test"], r["probas"]
        bc, ba, _, ece = calibration_metrics(y, proba)
        metrics[name] = (bc, ba)
        acc_mean = float(np.mean(r["fold_accs"]))
        acc_std = float(np.std(r["fold_accs"]))
        summary["models"][name] = {
            "acc_mean": acc_mean,
            "acc_std": acc_std,
            "fold_accs": [round(a, 4) for a in r["fold_accs"]],
            "pooled_acc": float(accuracy_score(y, proba.argmax(1))),
            "macro_f1": float(f1_score(y, proba.argmax(1), average="macro")),
            "brier": brier_multiclass(y, proba),
            "ece": float(ece),
        }

    header = f"{'model':<16} {'acc (mean+-std)':<18} {'pooled':<8} {'macro-F1':<9} {'Brier':<8} {'ECE':<8}"
    print(header)
    print("-" * len(header))
    for name, m in summary["models"].items():
        print(f"{MODELS[name]:<16} {m['acc_mean']:.4f}±{m['acc_std']:.4f}     "
              f"{m['pooled_acc']:.4f}   {m['macro_f1']:.4f}   {m['brier']:.4f}  {m['ece']:.4f}")

    (RESULTS_DIR / "comparison.json").write_text(json.dumps(summary, indent=2))
    plot_reliability(metrics, FIGURES_DIR)
    plot_confidence_accuracy(metrics, FIGURES_DIR)
    plot_confusion(results, FIGURES_DIR)
    print(f"\nfigures -> {FIGURES_DIR}/, comparison -> {RESULTS_DIR}/comparison.json")


if __name__ == "__main__":
    main()
