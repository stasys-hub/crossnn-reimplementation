"""Train the crossNN brain-tumor model (Yuan et al., Nat. Cancer 2025) with 5-fold CV.

Implements the paper's setup: a single linear layer without bias + softmax,
per-sample random feature masking with rate 99.75% during training, Adam,
1,000 epochs. Masked features contribute nothing and get no gradient.

Masking is sampled in its exact equivalent form: per sample, draw
k ~ Binomial(366263, 1 - p) and k distinct uniformly distributed feature
columns (identical distribution to the paper's per-feature Bernoulli mask;
the forward pass then touches only ~0.25% of the feature matrix). Because the
model is linear, the weight gradient is computed directly
(gradient * kept values) and scattered only into kept columns, avoiding
autograd's dense backward over the 366263 x 91 weight matrix.

Test-fold probabilities are written to docs/results/crossnn/ (binarized
encoding) or docs/results/crossnn_beta/ (--encoding beta).

With --encoding beta the model is trained on raw beta values z-scored per
feature using training-fold statistics only; masked features are encoded as
0, which after standardization is mean imputation - the same semantics as
the paper's binary scheme (where 0 is also ~the per-feature mean).

Usage:
    uv run python -m scripts.train_crossnn [--epochs 1000] [--encoding bin|beta]
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from scripts.common import (
    BIN_PATH,
    LEARNING_RATE,
    MASK_RATE,
    N_CLASSES,
    N_EPOCHS,
    RESULTS_DIR,
    SEED,
    cv_splits,
    load_classes,
)


def load_data(path: Path, encoding: str) -> tuple[torch.Tensor, torch.Tensor]:
    with h5py.File(path, "r") as f:
        key = "X_bin" if encoding == "bin" else "X_beta"
        x = torch.from_numpy(f[key][:])
        y = np.unique(f["Dx"][:].astype(str), return_inverse=True)[1]
    return x, torch.from_numpy(y)


def masked_forward_grad(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor,
                        mask_rate: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample masked forward + exact weight gradient (no autograd).

    Exact equivalent of the paper's per-feature Bernoulli masking: the kept
    set is a uniformly random k-subset with k ~ Binomial(p, 1 - mask_rate).
    The linear weight gradient is g (gradient wrt logits) outer-product the
    kept values, scattered only into kept columns.
    """
    n, p = x.shape
    c = w.shape[0]
    dev = x.device
    k = torch.distributions.binomial.Binomial(p, 1.0 - mask_rate).sample((n,)).long()
    logits = torch.empty(n, c, device=dev)
    grad = torch.zeros(c, p, device=dev)
    for i in range(n):
        ki = int(k[i])
        if ki == 0:
            logits[i] = 0.0
            continue
        cand = (torch.rand(ki, device=dev) * p).long()
        uniq = torch.unique(cand)
        while uniq.numel() < ki:
            cand = torch.cat([uniq, (torch.rand(ki - uniq.numel(), device=dev) * p).long()])
            uniq = torch.unique(cand)
        xv = x[i, uniq].float()
        logits[i] = xv @ w[:, uniq].t()
        g = torch.softmax(logits[i], 0) - F.one_hot(y[i], c).float()
        grad[:, uniq] += g[:, None] * xv
    return logits, grad


def dense_logits(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32) @ w.t()


def train_fold(x: torch.Tensor, y: torch.Tensor, train: np.ndarray, test: np.ndarray,
               args: argparse.Namespace, fold: int) -> tuple[np.ndarray, float]:
    model = torch.nn.Linear(x.shape[1], N_CLASSES, bias=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    x_t, y_t = x[train], torch.as_tensor(y[train])
    y_e = torch.as_tensor(y[test])

    t0 = time.time()
    for epoch in range(args.epochs):
        logits, g = masked_forward_grad(x_t, model.weight, y_t, args.mask_rate)
        model.weight.grad = g
        optimizer.step()
        if (epoch + 1) % 100 == 0:
            train_acc = float((logits.argmax(1) == y_t).float().mean().item())
            print(f"  fold {fold}: epoch {epoch + 1}/{args.epochs} "
                  f"loss {F.cross_entropy(logits, y_t).item():.4f} "
                  f"train acc {train_acc:.4f} [{time.time() - t0:.0f}s]")

    with torch.no_grad():
        probs = F.softmax(dense_logits(x[test], model.weight), dim=1)
    acc = float((probs.argmax(1) == y_e).float().mean().item())
    return probs.numpy(), acc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=N_EPOCHS)
    ap.add_argument("--mask-rate", type=float, default=MASK_RATE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--encoding", type=str, choices=["bin", "beta"], default="bin")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()
    if args.outdir is None:
        args.outdir = RESULTS_DIR / ("crossnn" if args.encoding == "bin" else "crossnn_beta")

    torch.manual_seed(SEED)
    classes, y = load_classes()
    x, y = load_data(BIN_PATH, args.encoding)
    print(f"data: {tuple(x.shape)} {x.dtype} ({args.encoding}), "
          f"{len(classes)} classes, device={args.device}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    folds = cv_splits(y.numpy())
    accs = []
    summary = {"folds": {}}
    for fold, (train, test) in enumerate(folds):
        if args.encoding == "beta":
            mean = x[train].mean(0)
            std = x[train].std(0)
            std[std < 1e-8] = 1.0
            x.sub_(mean)
            x.div_(std)
            probs, acc = train_fold(x, y, train, test, args, fold)
            x.mul_(std)
            x.add_(mean)
        else:
            probs, acc = train_fold(x, y, train, test, args, fold)
        np.savez(args.outdir / f"fold{fold}.npz",
                 probas=probs, y_test=y[test].numpy(), y_train=y[train].numpy(), acc=acc)
        accs.append(acc)
        summary["folds"][str(fold)] = {
            "acc": acc, "n_train": len(train), "n_test": len(test)
        }
        print(f"  fold {fold}: test accuracy {acc:.4f}")

    summary["acc_mean"] = float(np.mean(accs))
    summary["acc_std"] = float(np.std(accs))
    summary["config"] = {k: str(v) for k, v in vars(args).items()}
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nCV accuracy: {summary['acc_mean']:.4f} +/- {summary['acc_std']:.4f}")
    print(f"results -> {args.outdir}/")


if __name__ == "__main__":
    main()
