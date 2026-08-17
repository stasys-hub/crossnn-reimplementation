# crossNN reimplementation

Re-implementation of the crossNN framework (Yuan et al., *Nature Cancer*
2025) for cross-platform DNA-methylation-based tumor classification, plus
the classical baselines I ran against it and a continuous-input variant
that beats both. Written up in the blog post
["Methylation is a number - not a letter"](https://genomancer.dev/blog/methylation-is-a-number-not-a-letter).

## Data and references

The 9 GB reference matrix is **not** part of this repository.

- **Training data**: Heidelberg brain tumor methylation classifier v11b4
  reference set, 2,801 samples x 428,799 450K probes, 91 methylation
  classes. Download from GEO,
  [GSE90496](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE90496)
  (Capper et al., *Nature* 2018,
  [doi](https://doi.org/10.1038/nature26000)), and place it as
  `Data/Capper_et_al.h5` containing `betaValues` (428,799 x 2,801),
  `probeIDs`, `sampleIDs` and `Dx`.
- **The paper being reimplemented**: crossNN, Yuan et al., *Nature
  Cancer* 2025, [doi](https://doi.org/10.1038/s43018-025-00976-5). The
  binarization threshold (0.6), mask rate (99.75%), optimizer and epoch
  count follow the paper; the preprocessing script hard-asserts the
  paper's 366,263 informative probes.
- The reference PDFs live in `external/literature/` locally and are not
  redistributed here.

Everything else (`Data/binarized.h5`, the venv) is derived and ignored.

## Pipeline

```bash
uv run python -m scripts.preprocess          # ~2 min: binarize + filter -> Data/binarized.h5
uv run python -m scripts.train_crossnn       # ~2 h: masked linear model, 5-fold CV (binarized)
uv run python -m scripts.train_crossnn --encoding beta   # same, raw beta + z-score (best)
uv run python -m scripts.train_baselines     # ~1 min: RF / GNB / BernoulliNB, same folds
uv run python -m scripts.evaluate            # comparison table, calibration, figures
```

All models share the same stratified 5-fold splits (fixed seed), so the
comparison is direct. Preprocessing also caches raw beta values sample-major
for the GaussianNB baseline (feature selection always happens inside folds).

## Results (5-fold CV, MC level)

| Model | Accuracy (mean ± std) | macro-F1 | Brier | ECE |
|---|---|---|---|---|
| **crossNN continuous (raw beta, z-scored)** | **96.72 ± 0.69%** | **0.965** | **0.0007** | **0.033** |
| crossNN (binarized, 99.75% masking) | 96.00 ± 1.06% | 0.949 | 0.0009 | 0.040 |
| GaussianNB (raw beta, F top-10k) | 92.40 ± 1.23% | 0.908 | 0.0017 | 0.076 |
| RandomForest (500 trees, chi2 top-10k) | 91.11 ± 0.47% | 0.892 | 0.0026 | 0.273 |
| BernoulliNB (binarized, chi2 top-10k) | 72.33 ± 0.65% | 0.577 | 0.0061 | 0.275 |

Both crossNN variants reproduce the paper's 96.11 ± 0.86% (binarized) — the
continuous variant (not tested in the paper) adds +0.7 pp with better
calibration and fold stability. Classical baselines are overconfident
(ECE ≥ 0.27 for RF/BernoulliNB). Figures: `docs/figures/calibration_reliability.png`,
`confidence_accuracy.png`, `confusion_*.png`; raw numbers: `docs/results/comparison.json`.
