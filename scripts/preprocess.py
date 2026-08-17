"""Preprocess the Capper et al. reference set for training.

Binarizes beta values (threshold 0.6 -> +1/-1, NaN -> 0), removes
zero-variance probes and writes a sample-major cache:

    Data/binarized.h5
        X_bin    (2801, 366263) int8     binarized features, samples x probes
        X_beta   (2801, 366263) float32  raw beta values, samples x probes
        probeIDs / sampleIDs / Dx / class_names / kept_probe_mask

The retained feature count is verified against the crossNN paper (366,263).
The sample-major layout makes per-sample and per-feature-block access fast
for training and feature selection (the source file is probe-major).

Usage:
    uv run python -m scripts.preprocess [--data Data/Capper_et_al.h5] [--out Data/binarized.h5]
"""

import argparse
import time
from pathlib import Path

import h5py
import numpy as np

from scripts.common import (
    BIN_PATH,
    BINARIZATION_THRESHOLD,
    DATA_PATH,
    binarize,
    informative_mask,
)

ROW_BLOCK = 20_000
EXPECTED_INFORMATIVE = 366_263
EXPECTED_N_CLASSES = 91


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--out", type=Path, default=BIN_PATH)
    args = ap.parse_args()

    t0 = time.time()
    with h5py.File(args.data, "r") as src, h5py.File(args.out, "w") as dst:
        beta = src["betaValues"]
        n_probes, n_samples = beta.shape
        dx = src["Dx"][:].astype(str)
        probe_ids = src["probeIDs"][:].astype(str)
        sample_ids = src["sampleIDs"][:].astype(str)
        classes = np.unique(dx)
        if len(classes) != EXPECTED_N_CLASSES:
            raise SystemExit(f"expected {EXPECTED_N_CLASSES} classes, got {len(classes)}")

        meth_count = np.zeros(n_probes, dtype=np.int64)
        for i in range(0, n_probes, ROW_BLOCK):
            blk = beta[i : i + ROW_BLOCK]
            meth_count[i : i + ROW_BLOCK] = (blk > BINARIZATION_THRESHOLD).sum(axis=1)
        kept = informative_mask(meth_count, n_samples)
        n_keep = int(kept.sum())
        if n_keep != EXPECTED_INFORMATIVE:
            raise SystemExit(f"expected {EXPECTED_INFORMATIVE} informative probes, got {n_keep}")
        probe_idx = np.flatnonzero(kept)
        print(f"informative probes: {n_keep}/{n_probes} (matches crossNN paper) "
              f"[{time.time() - t0:.0f}s]")

        x_bin = dst.create_dataset("X_bin", (n_samples, n_keep), dtype="i1",
                                   chunks=(256, 8192))
        x_beta = dst.create_dataset("X_beta", (n_samples, n_keep), dtype="f4",
                                    chunks=(256, 8192))
        dst.create_dataset("probeIDs", data=probe_ids[kept].astype(h5py.string_dtype()))
        dst.create_dataset("sampleIDs", data=sample_ids.astype(h5py.string_dtype()))
        dst.create_dataset("Dx", data=dx.astype(h5py.string_dtype()))
        dst.create_dataset("class_names", data=classes.astype(h5py.string_dtype()))
        dst.create_dataset("kept_probe_mask", data=kept)

        col = 0
        for i in range(0, n_probes, ROW_BLOCK):
            blk = beta[i : i + ROW_BLOCK]
            sel = probe_idx[(probe_idx >= i) & (probe_idx < i + ROW_BLOCK)]
            if len(sel):
                sub = blk[sel - i]
                x_bin[:, col : col + len(sel)] = binarize(sub).T
                x_beta[:, col : col + len(sel)] = sub.T.astype(np.float32)
                col += len(sel)
            print(f"  binarizing {min(i + ROW_BLOCK, n_probes)}/{n_probes} probes "
                  f"({time.time() - t0:.0f}s)", end="\r")
        assert col == n_keep
    print(f"\ndone in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
