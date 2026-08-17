"""Train classical baseline classifiers with 5-fold CV.

Uses the same stratified folds as the crossNN model. Feature selection
happens inside each fold on the training part only (no leakage):

- RandomForest and BernoulliNB: chi2 top-k on binarized features
- GaussianNB: ANOVA F-score top-k on raw beta values

Per-fold test probabilities are written to docs/results/baselines/.

Usage:
    uv run python -m scripts.train_baselines [--k 10000] [--trees 500]
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import chi2, f_classif
from sklearn.naive_bayes import BernoulliNB, GaussianNB

from scripts.common import (
    BIN_PATH,
    K_FEATURES,
    RESULTS_DIR,
    SEED,
    cv_splits,
    load_classes,
)

FEATURE_BLOCK = 8_192


def top_k(x: h5py.Dataset, idx: np.ndarray, y: np.ndarray, scorer, k: int,
          nonnegative: bool = False) -> np.ndarray:
    """Blockwise per-feature score over the full feature axis, return top-k indices."""
    n_probes = x.shape[1]
    scores = np.full(n_probes, -np.inf)
    for i in range(0, n_probes, FEATURE_BLOCK):
        blk = x[:, i : i + FEATURE_BLOCK][idx]
        if nonnegative:
            blk = (blk + 1) // 2
        scores[i : i + blk.shape[1]] = scorer(blk, y)[0]
    scores[np.isnan(scores)] = -np.inf
    return np.argpartition(scores, -k)[-k:]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=K_FEATURES)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--outdir", type=Path, default=RESULTS_DIR / "baselines")
    args = ap.parse_args()

    _, y = load_classes()
    folds = cv_splits(y)
    args.outdir.mkdir(parents=True, exist_ok=True)

    results = {"folds": {}}
    accs = {"random_forest": [], "gaussian_nb": [], "bernoulli_nb": []}

    with h5py.File(BIN_PATH, "r") as f:
        x_bin = f["X_bin"]
        x_beta = f["X_beta"]
        for fold, (train, test) in enumerate(folds):
            t0 = time.time()
            y_t = y[train]

            cols_chi2 = np.sort(top_k(x_bin, train, y_t, chi2, args.k, nonnegative=True))
            cols_f = np.sort(top_k(x_beta, train, y_t, f_classif, args.k))

            xn = x_bin[:, cols_chi2]          # (n, k) int8, binarized
            xb = x_beta[:, cols_f]            # (n, k) float32, raw beta
            xn01 = (xn + 1) // 2              # {-1,+1} -> {0,1} for BernoulliNB

            rf = RandomForestClassifier(n_estimators=args.trees, n_jobs=-1,
                                        random_state=SEED)
            rf.fit(xn[train], y_t)
            proba_rf = rf.predict_proba(xn[test])

            bnb = BernoulliNB(alpha=1.0)
            bnb.fit(xn01[train], y_t)
            proba_bnb = bnb.predict_proba(xn01[test])

            gnb = GaussianNB()
            gnb.fit(xb[train], y_t)
            proba_gnb = gnb.predict_proba(xb[test])

            np.savez(args.outdir / f"fold{fold}.npz",
                     probas_rf=proba_rf, probas_gnb=proba_gnb, probas_bnb=proba_bnb,
                     y_test=y[test], y_train=y_t,
                     cols_chi2=cols_chi2, cols_f=cols_f,
                     acc_rf=float((proba_rf.argmax(1) == y[test]).mean()),
                     acc_gnb=float((proba_gnb.argmax(1) == y[test]).mean()),
                     acc_bnb=float((proba_bnb.argmax(1) == y[test]).mean()))

            for name, acc in zip(accs,
                                 ((proba_rf.argmax(1) == y[test]).mean(),
                                  (proba_gnb.argmax(1) == y[test]).mean(),
                                  (proba_bnb.argmax(1) == y[test]).mean())):
                accs[name].append(float(acc))
            results["folds"][str(fold)] = {
                "rf": float((proba_rf.argmax(1) == y[test]).mean()),
                "gnb": float((proba_gnb.argmax(1) == y[test]).mean()),
                "bnb": float((proba_bnb.argmax(1) == y[test]).mean()),
            }
            print(f"  fold {fold}: rf {results['folds'][str(fold)]['rf']:.4f} "
                  f"gnb {results['folds'][str(fold)]['gnb']:.4f} "
                  f"bnb {results['folds'][str(fold)]['bnb']:.4f} "
                  f"[{time.time() - t0:.0f}s]")

    for name, lst in accs.items():
        results[name] = {"acc_mean": float(np.mean(lst)), "acc_std": float(np.std(lst))}
        print(f"{name}: {results[name]['acc_mean']:.4f} +/- {results[name]['acc_std']:.4f}")
    results["config"] = {k: str(v) for k, v in vars(args).items()}
    (args.outdir / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
