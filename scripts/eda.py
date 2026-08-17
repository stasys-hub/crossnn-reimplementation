"""Exploratory data analysis of the Capper et al. reference methylation dataset.

Reproduces all numbers and figures reported in docs/data_overview.md.

The HDF5 file contains the Heidelberg brain tumor classifier v11b4 reference
set (GSE90496, Capper et al., Nature 2018):

    betaValues : (428_799 probes, 2_801 samples) float64 methylation beta values
    probeIDs   : (428_799,) Illumina 450K probe IDs (cg...)
    sampleIDs  : (2_801,) anonymized sample IDs ("SAMPLE n")
    Dx         : (2_801,) methylation class labels (91 classes)

The 9.6 GB beta matrix is processed in a single chunked pass (row blocks),
so the script runs with a modest memory footprint.

Usage:
    uv run scripts/eda.py [--data Data/Capper_et_al.h5] [--outdir docs/figures]
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

BINARIZATION_THRESHOLD = 0.6  # crossNN paper: beta > 0.6 -> methylated
N_PCA_PROBES = 50_000  # random informative probes used for the PCA overview
ROW_BLOCK = 20_000  # probes per read block (~450 MB float64)
SEED = 42


def compute_stats(data_path: Path, n_pca_probes: int, seed: int) -> dict:
    """Single chunked pass over the beta matrix collecting all statistics."""
    with h5py.File(data_path, "r") as f:
        beta = f["betaValues"]
        dx = f["Dx"][:].astype(str)
        probe_ids = f["probeIDs"][:].astype(str)
        sample_ids = f["sampleIDs"][:].astype(str)
        n_probes, n_samples = beta.shape

        classes, cls_inv = np.unique(dx, return_inverse=True)
        cls_cnt = np.bincount(cls_inv)

        # accumulators
        nan_count = np.zeros(n_probes, dtype=np.int64)
        s1 = np.zeros(n_probes)  # sum of betas per probe
        s2 = np.zeros(n_probes)  # sum of squared betas per probe
        meth_count = np.zeros(n_probes, dtype=np.int64)  # betas > threshold
        sample_sum = np.zeros(n_samples)
        cls_meth_sum = np.zeros(len(classes))
        hist_edges = np.linspace(0.0, 1.0, 101)
        hist = np.zeros(len(hist_edges) - 1, dtype=np.int64)

        # random probe subsample for the PCA (drawn from all probes; only
        # informative ones are kept afterwards -> may end up slightly smaller)
        rng = np.random.default_rng(seed)
        pca_idx = np.sort(rng.choice(n_probes, n_pca_probes, replace=False))
        X_bin = np.empty((n_samples, len(pca_idx)), dtype=np.int8)

        t0 = time.time()
        cursor = 0
        for i in range(0, n_probes, ROW_BLOCK):
            blk = beta[i : i + ROW_BLOCK, :]
            isn = np.isnan(blk)
            nan_count[i : i + ROW_BLOCK] = isn.sum(axis=1)
            binz = (~isn) & (blk > BINARIZATION_THRESHOLD)
            meth_count[i : i + ROW_BLOCK] = binz.sum(axis=1)
            x = np.where(isn, 0.0, blk)
            s1[i : i + ROW_BLOCK] = x.sum(axis=1)
            s2[i : i + ROW_BLOCK] = (x * x).sum(axis=1)
            sample_sum += x.sum(axis=0)
            np.add.at(cls_meth_sum, cls_inv, binz.sum(axis=0))
            hist += np.histogram(blk[~isn], bins=hist_edges)[0]

            take = pca_idx[(pca_idx >= i) & (pca_idx < i + ROW_BLOCK)]
            if len(take):
                rows = take - i
                X_bin[:, cursor : cursor + len(rows)] = binz[rows].T.astype(np.int8)
                cursor += len(rows)
            print(f"  processed {min(i + ROW_BLOCK, n_probes)}/{n_probes} probes "
                  f"({time.time() - t0:.0f}s)", end="\r")
        print()

    n_valid = n_samples - nan_count
    mean = s1 / np.maximum(n_valid, 1)
    var = s2 / np.maximum(n_valid, 1) - mean**2
    meth_frac = meth_count / np.maximum(n_valid, 1)

    always_meth = meth_frac == 1.0
    always_unmeth = meth_frac == 0.0
    informative = ~(always_meth | always_unmeth)

    # drop non-informative probes that ended up in the PCA subsample
    keep = informative[pca_idx]
    X_bin = X_bin[:, keep]
    pca_idx = pca_idx[keep]

    return {
        "n_probes": n_probes,
        "n_samples": n_samples,
        "probe_ids": probe_ids,
        "sample_ids": sample_ids,
        "classes": classes,
        "cls_inv": cls_inv,
        "cls_cnt": cls_cnt,
        "nan_total": int(nan_count.sum()),
        "probes_with_nan": int((nan_count > 0).sum()),
        "hist": hist,
        "hist_edges": hist_edges,
        "meth_frac": meth_frac,
        "var": var,
        "n_always_meth": int(always_meth.sum()),
        "n_always_unmeth": int(always_unmeth.sum()),
        "n_informative": int(informative.sum()),
        "sample_mean_beta": sample_sum / n_probes,
        "cls_meth_frac": cls_meth_sum / (cls_cnt * n_probes),
        "X_bin": X_bin,
        "n_pca_probes": int(X_bin.shape[1]),
    }


def plot_class_distribution(classes, cls_cnt, outdir: Path) -> None:
    order = np.argsort(cls_cnt)
    labels = classes[order]
    counts = cls_cnt[order]
    is_ctrl = np.array([c.startswith("CONTR") for c in labels])
    colors = np.where(is_ctrl, "#4c9f70", "#4878cf")

    fig, ax = plt.subplots(figsize=(8, 18))
    ax.barh(np.arange(len(labels)), counts, color=colors)
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=7)
    ax.set_xlabel("Number of samples")
    ax.set_title(f"Samples per methylation class (n classes = {len(labels)}, "
                 f"n samples = {counts.sum()})\ngreen = non-tumor control classes")
    for i, c in enumerate(counts):
        ax.text(c + 0.5, i, str(c), va="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(outdir / "class_distribution.png", dpi=150)
    plt.close(fig)


def plot_beta_distribution(hist, edges, meth_frac, outdir: Path) -> None:
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].bar(centers, hist / 1e6, width=0.01)
    axes[0].axvline(BINARIZATION_THRESHOLD, color="red", ls="--",
                    label=f"crossNN threshold = {BINARIZATION_THRESHOLD}")
    axes[0].set_xlabel("Beta value")
    axes[0].set_ylabel("Count (millions)")
    axes[0].set_title("Distribution of all beta values (full matrix)")
    axes[0].legend()

    axes[1].hist(meth_frac, bins=100, color="#4878cf")
    axes[1].set_xlabel(f"Fraction of samples with beta > {BINARIZATION_THRESHOLD}")
    axes[1].set_ylabel("Number of probes")
    axes[1].set_yscale("log")
    axes[1].set_title("Per-probe methylated fraction\n(extremes are removed as uninformative)")
    fig.tight_layout()
    fig.savefig(outdir / "beta_distribution.png", dpi=150)
    plt.close(fig)


def plot_feature_selection(n_probes, n_always_meth, n_always_unmeth, n_informative,
                           outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ["All probes", "Always unmethylated\n(removed)", "Always methylated\n(removed)",
              "Informative\n(retained)"]
    values = [n_probes, n_always_unmeth, n_always_meth, n_informative]
    colors = ["#4878cf", "#d65f5f", "#d65f5f", "#4c9f70"]
    bars = ax.bar(labels, values, color=colors)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 5000, f"{v:,}",
                ha="center", fontsize=9)
    ax.set_ylabel("Number of CpG probes")
    ax.set_ylim(0, n_probes * 1.12)
    ax.set_title(f"Binarization at beta = {BINARIZATION_THRESHOLD} + zero-variance filtering\n"
                 f"reproduces the {n_informative:,} features used in the crossNN paper")
    fig.tight_layout()
    fig.savefig(outdir / "feature_selection.png", dpi=150)
    plt.close(fig)


def plot_sample_class_qc(sample_mean_beta, classes, cls_meth_frac, cls_cnt,
                         outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 11),
                             gridspec_kw={"width_ratios": [1, 1.3]})

    axes[0].hist(sample_mean_beta, bins=60, color="#4878cf", orientation="horizontal")
    axes[0].set_ylabel("Mean beta value across all probes")
    axes[0].set_xlabel("Number of samples")
    axes[0].set_title("Per-sample mean beta\n(genome-wide methylation level)")

    order = np.argsort(cls_meth_frac)
    axes[1].barh(np.arange(len(classes)), cls_meth_frac[order],
                 color=np.where([c.startswith("CONTR") for c in classes[order]],
                                "#4c9f70", "#4878cf"))
    axes[1].set_yticks(np.arange(len(classes)), classes[order], fontsize=6)
    axes[1].set_xlabel(f"Fraction of probes with beta > {BINARIZATION_THRESHOLD}")
    axes[1].set_title("Per-class methylated fraction\n(green = controls)")
    fig.tight_layout()
    fig.savefig(outdir / "sample_class_qc.png", dpi=150)
    plt.close(fig)


def plot_pca(X_bin, classes, cls_inv, cls_cnt, outdir: Path) -> None:
    X = X_bin.astype(np.float32)
    pca = PCA(n_components=2, svd_solver="randomized", random_state=SEED)
    emb = pca.fit_transform(X)

    groups = np.array([c.split(",")[0].strip() for c in classes])
    top = {g for g, _ in sorted(zip(*np.unique(groups, return_counts=True)),
                                key=lambda t: -t[1])[:12]}
    point_group = np.array([g if g in top else "other" for g in groups[cls_inv]])

    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(10, 7))
    for k, g in enumerate(sorted(top)):
        m = point_group == g
        ax.scatter(emb[m, 0], emb[m, 1], s=4, color=cmap(k % 20), label=g, alpha=0.8)
    m = point_group == "other"
    ax.scatter(emb[m, 0], emb[m, 1], s=3, color="lightgrey", label="other", alpha=0.5)
    var_expl = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({var_expl[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({var_expl[1]:.1f}% var)")
    ax.set_title(f"PCA of binarized beta values ({X.shape[1]:,} random informative probes)\n"
                 f"samples colored by tumor group (top 12 by size)")
    ax.legend(markerscale=3, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(outdir / "pca_binarized.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("Data/Capper_et_al.h5"))
    ap.add_argument("--outdir", type=Path, default=Path("docs/figures"))
    ap.add_argument("--n-pca-probes", type=int, default=N_PCA_PROBES)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading and scanning {args.data} ...")
    s = compute_stats(args.data, args.n_pca_probes, args.seed)

    summary = {
        "shape": [s["n_probes"], s["n_samples"]],
        "n_classes": len(s["classes"]),
        "n_control_classes": int(sum(c.startswith("CONTR") for c in s["classes"])),
        "class_size_min": int(s["cls_cnt"].min()),
        "class_size_median": int(np.median(s["cls_cnt"])),
        "class_size_max": int(s["cls_cnt"].max()),
        "nan_total": s["nan_total"],
        "probes_with_nan": s["probes_with_nan"],
        "always_methylated_removed": s["n_always_meth"],
        "always_unmethylated_removed": s["n_always_unmeth"],
        "informative_probes": s["n_informative"],
        "sample_mean_beta_min": float(s["sample_mean_beta"].min()),
        "sample_mean_beta_max": float(s["sample_mean_beta"].max()),
    }
    print(json.dumps(summary, indent=2))
    (args.outdir / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    print("Generating figures ...")
    plot_class_distribution(s["classes"], s["cls_cnt"], args.outdir)
    plot_beta_distribution(s["hist"], s["hist_edges"], s["meth_frac"], args.outdir)
    plot_feature_selection(s["n_probes"], s["n_always_meth"], s["n_always_unmeth"],
                           s["n_informative"], args.outdir)
    plot_sample_class_qc(s["sample_mean_beta"], s["classes"], s["cls_meth_frac"],
                         s["cls_cnt"], args.outdir)
    plot_pca(s["X_bin"], s["classes"], s["cls_inv"], s["cls_cnt"], args.outdir)
    print(f"Figures written to {args.outdir}/")


if __name__ == "__main__":
    main()
