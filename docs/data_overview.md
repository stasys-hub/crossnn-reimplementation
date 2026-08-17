# Project notes: crossNN re-implementation

Goal: reimplement the crossNN framework (Yuan et al., *Nature Cancer* 2025) for
cross-platform DNA-methylation-based tumor classification, starting with the
brain tumor model.

Reproduce all numbers and figures in this document with:

```bash
uv run scripts/eda.py        # ~2.5 min, writes figures + eda_summary.json to docs/figures/
```

## Reproduced: brain-tumor crossNN (5-fold CV, MC level)

```bash
uv run python -m scripts.preprocess        # binarize + filter -> Data/binarized.h5
uv run python -m scripts.train_crossnn     # 1,000 epochs, 99.75% masking, Adam (binarized)
uv run python -m scripts.train_crossnn --encoding beta   # raw beta + per-fold z-score (best)
uv run python -m scripts.train_baselines   # RF / GaussianNB / BernoulliNB, same folds
uv run python -m scripts.evaluate          # table, calibration, confusion matrices
```

| Model | Accuracy (mean ± std) | macro-F1 | Brier | ECE |
|---|---|---|---|---|
| **crossNN continuous (raw beta, z-scored)** | **96.72 ± 0.69%** | **0.965** | **0.0007** | **0.033** |
| crossNN (linear, no bias, 99.75% masking, binarized) | 96.00 ± 1.06% | 0.949 | 0.0009 | 0.040 |
| GaussianNB (raw beta, ANOVA-F top-10k) | 92.40 ± 1.23% | 0.908 | 0.0017 | 0.076 |
| RandomForest (500 trees, chi2 top-10k, binarized) | 91.11 ± 0.47% | 0.892 | 0.0026 | 0.273 |
| BernoulliNB (binarized, chi2 top-10k) | 72.33 ± 0.65% | 0.577 | 0.0061 | 0.275 |

**crossNN matches the paper's 96.11 ± 0.86% within noise** (binarized:
fold-to-fold std 1.06% vs the paper's 0.86%). The continuous variant —
which the paper never tested — strictly adds information (binarization
throws away the 0.6–1.0 tail of the beta distribution) and improves on all
metrics: +0.7 pp accuracy, tighter fold spread (0.69%), better macro-F1
(0.965) and the best calibration of any model (ECE 0.033). Masked features
are encoded as 0, which after per-fold z-scoring is mean imputation — the
same semantics as the binary scheme (where 0 ≈ per-feature mean).

Implementation notes (faithful to the paper; details the paper leaves open):
- Linear layer without bias + softmax, Adam (lr 1e-3), full-batch steps.
- Per-sample masking sampled as the exact equivalent of the paper's
  per-feature Bernoulli mask: k ~ Binomial(366,263, 1 − p) then k distinct
  uniform feature columns; masked columns get no gradient.
- The weight gradient is computed directly (linear model) and scattered only
  into kept columns — avoids autograd's dense backward over the 33M weights.
- GNB sees raw beta values (Gaussian assumption), RF / BernoulliNB see the
  binarized encoding; RF/BernoulliNB use chi2-selected features, GNB
  F-score-selected (each scored on its own encoding).

Figures: `docs/figures/calibration_reliability.png`, `confidence_accuracy.png`,
`confusion_{model}.png`; machine-readable: `docs/results/comparison.json`.

## Literature summary (`external/literature/`)

| File | Paper | Relevance |
|---|---|---|
| `crossNN.pdf` | Yuan et al., Nat. Cancer 2025 | The method we reimplement. Single-layer linear NN (no bias) + softmax on binarized CpG features; random masking during training makes it platform-agnostic. |
| `explainable.pdf` | Benfatto et al., Nat. Commun. 2025 | XAI analysis of the original Heidelberg RF classifier (same training set). Useful to biologically validate our model's feature importances. |
| `compariosn.pdf` | Tran et al., npj Precis. Oncol. 2024 | RF / kNN / MLP benchmark trained on the same GSE90496 reference. Baseline numbers for model comparison. |

### crossNN key specifications (brain tumor model)

- **Training data**: Heidelberg brain tumor classifier v11b4 reference (GSE90496,
  Capper et al. 2018) — 2,801 samples, 82 tumor methylation classes (MC) + 9
  non-tumor control classes = **91 classes**, Illumina 450K arrays.
- **Encoding**: beta > 0.6 → `+1` (methylated); beta ≤ 0.6 → `−1` (unmethylated);
  missing/not covered → `0`.
- **Feature selection**: drop probes that are always methylated or always
  unmethylated across all samples → **366,263 features** retained.
- **Architecture**: input layer fully connected to output layer, **no bias**
  (i.e. a linear model), softmax over 91 classes.
- **Training**: random feature masking with rate **p = 99.75%**, **1,000 epochs**,
  Adam optimizer, PyTorch. Masked features are encoded as 0.
- **Inference cutoffs** (from per-platform CV): microarray score > 0.4,
  sequencing score > 0.2.
- **Reference performance**: 5-fold CV accuracy 96.11 ± 0.86% (MC level),
  99.07 ± 0.21% (MC family level); independent validation on 2,090 samples
  across 7 platforms, overall accuracy 0.91 MC / 0.96 MCF.
- **Pan-cancer model** (for later): 8,382 samples / 178 tumor types, 281,232
  features, masking 99.5%, 3,000 epochs. Training data on Zenodo
  (doi:10.5281/zenodo.14006255).

## The dataset (`Data/Capper_et_al.h5`, 9.0 GB)

The file is the GSE90496 / v11b4 reference set converted to HDF5 — exactly the
training set used for the crossNN brain tumor model.

### Structure

| Dataset | Shape | dtype | Content |
|---|---|---|---|
| `betaValues` | (428,799, 2,801) | float64 | Methylation beta values, **probes × samples** |
| `probeIDs` | (428,799,) | S11 | Illumina 450K probe IDs (`cg...`) |
| `sampleIDs` | (2,801,) | S12 | Anonymized IDs (`SAMPLE n`) |
| `Dx` | (2,801,) | S17 | Methylation class label per sample |

### Key numbers

- **Shape**: 428,799 CpG probes × 2,801 samples (1.2 × 10⁹ values, float64).
- **Classes**: 91 (82 tumor + 9 `CONTR, *` control classes) ✓ matches the paper.
- **Class balance**: min 8 (e.g. `CONTR, CEBM`, `PLASMA`), median 21,
  max 143 (`GBM, RTK II`). Substantial imbalance → use stratified CV.
- **Missing values**: **zero NaNs** — the matrix is complete.
- **Beta range**: [0.0000, 0.9997], strongly bimodal (peaks ~0.07 and ~0.88).
- **Feature filtering**: 60,267 always-unmethylated + 2,269 always-methylated
  probes removed → **366,263 informative probes, an exact match with the
  crossNN paper** ✓. Our binarization + filtering procedure is correct.
- **Per-sample mean beta**: 0.313–0.601 (no failed/low-quality outliers).
- **Per-class methylated fraction**: 0.246 (`PITAD, STH DNS B`) to 0.584
  (`O IDH`). Biologically sensible: IDH-mutant gliomas are hypermethylated
  (CIMP phenotype), pituitary adenomas hypomethylated. The paper itself warns
  that global binarization may bias such classes — worth monitoring.

### Figures (`docs/figures/`)

![Samples per class](figures/class_distribution.png)

![Beta value distribution](figures/beta_distribution.png)

![Feature selection](figures/feature_selection.png)

![Sample and class QC](figures/sample_class_qc.png)

![PCA of binarized data](figures/pca_binarized.png)

The PCA (50k random informative probes, binarized) shows clear group-level
structure (MB, LGG, GBM, ATRT, EPN clusters), confirming that the binarized
signal separates tumor classes before any training.

### Quirks

- **Anonymized sample IDs** (`SAMPLE n`): no GSM accession, no linkage to
  clinical metadata (age/sex). Fine for training, but no metadata joins.
- **Label style differs from the paper**: abbreviated class names
  (`O IDH` = "IDH-mutant oligodendroglioma"), inconsistent whitespace
  (`PIN T,  PB B` has a double space). Normalize labels before mapping to
  methylation class families.
- **Probe-major storage** (probes × samples) with chunks of (10, 1000):
  row-wise (per-probe) access is fast; extracting single samples (columns) is
  slow. For training we should re-materialize the binarized matrix
  sample-major.
- **Storage is wasteful**: float64 → 9 GB. After binarization to {−1, 0, +1}
  int8, the matrix shrinks to ~1.2 GB.
- **Probes are pre-filtered**: 428,799 is the "high-quality" probe set of
  Capper et al., not the raw ~485k 450K probes. No additional probe QC needed.
- **No probe coordinates, no family labels** in the file (see below).

## What we still need (gap analysis vs. the paper)

| # | Item | Why | Where to get it |
|---|---|---|---|
| 1 | MC → MCF (methylation class family) mapping | Paper reports family-level accuracy; misclassifications within a family are clinically irrelevant | Suppl. Table of Capper et al. 2018 / crossNN GitLab repo |
| 2 | 450K probe manifest with hg19 coordinates | Sequencing platforms (nanopore/WGBS) deliver CpG *coordinates*, not probe IDs — needed to map them onto our feature space; also for interpretability (promoter/enhancer/island annotation) | Illumina GPL13534 manifest / minfi annotation packages / crossNN repo |
| 3 | Validation cohorts (optional) | Reproduce the cross-platform validation | GSE289137 (microarray), GSE289246 (nanopore + WGBS, bedMethyl), EGA EGAS50000000051 (targeted methyl-seq; requires access application) |
| 4 | Pretrained models + beta matrices (optional) | Benchmark against published weights; pan-cancer training data | Zenodo doi:10.5281/zenodo.14006255 |

**Bottom line**: nothing is missing to *train* our own brain-tumor crossNN
model — the training set is complete and verified, and every preprocessing and
hyperparameter choice is specified in the paper (and reproduced above: the
366,263-feature set matches exactly). The gaps are the family mapping and probe
annotation (needed for evaluation and cross-platform inference), and the
external validation cohorts (only needed to reproduce the paper's benchmarks).

## Next steps (todo)

- [x] Preprocess: binarize at 0.6 → {−1, +1}, keep the 366,263 informative probes,
      store sample-major as int8 (`scripts/preprocess.py`)
- [x] Implement model + masked training loop (PyTorch; mask rate 99.75%, 1,000
      epochs, Adam) with stratified 5-fold CV — ✅ 96.00 ± 1.06% (paper: 96.11 ± 0.86%)
- [x] Classical baselines with uncertainty (RF, GaussianNB, BernoulliNB) + full
      calibration analysis
- [x] **Continuous crossNN** (`--encoding beta`: raw beta + per-fold z-score,
      masked → 0 = mean imputation) — ✅ 96.72 ± 0.69%, beats the binarized
      model on every metric; not tested in the paper
- [ ] Obtain the MC → MCF (methylation class family) mapping (gap item 1)
      — e.g. from the crossNN GitLab repo or Capper et al. 2018 Suppl. Table
- [ ] **MCF-level evaluation**: aggregate predictions to family level
      (MC→MCF), report family accuracy + per-family confusion; expected to
      show most crossNN misclassifications land within-family (paper: 99.07%
      MCF accuracy vs 96.11% MC)
- [ ] Optional: two-stage hierarchical model (family → class) — likely
      accuracy gain + more interpretable clinical output; see "Interpretable
      alternatives" below
- [ ] Optional: cross-platform validation (gap item 3) using the paper's
      cutoffs (microarray score > 0.4, sequencing score > 0.2); probe
      manifest (gap item 2) for coordinate-based inference

## Interpretable alternatives to crossNN (ideas)

crossNN is a linear model — its 366,263 × 91 weight matrix is already the
most interpretable architecture class possible, but it is hard to *inspect*.
Simple upgrades that could beat it while keeping per-feature interpretability:

- **Continuous crossNN** — ✅ implemented and currently the best model
  (96.72 ± 0.69% vs 96.00 ± 1.06% binarized). Raw beta (z-scored) instead of
  {−1, +1}; binarization discards information (beta ≈ 0.7 vs 0.99 are both
  "+1") and the paper itself flags global-binarization bias for CIMP-like
  hypermethylated classes. Identical architecture, weights directly
  interpretable.
- **Sparse multinomial logistic regression (L1/elastic net)** on top-k probes
  — yields a short, inspectable per-class feature list (top ~10-100 CpG per
  class). Unlikely to match 96% on its own, but a useful feature-audit tool.
- **Two-stage hierarchy (MCF → MC)** — predict family first, then class
  within family; each stage a small linear model. More accurate than flat
  models on hierarchical label spaces and clinically natural.
- **Explainable Boosting Machine (EBM)** on a reduced probe set — additive,
  per-feature contribution curves, interpretable like a linear model while
  capturing nonlinearity; typically beats RF (our RF: 91.1%).

Validation angle: `external/literature/explainable.pdf` (Benfatto et al.)
analyzed feature importances of the original Heidelberg RF on the same
training set — a good external reference for sanity-checking any
model's top features (promoter/insulator enrichment, etc.).
