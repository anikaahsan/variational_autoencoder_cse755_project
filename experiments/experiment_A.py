"""Experiment A: beta sweep (R1_baseline, R2_beta2, R3_beta8).

Compares beta = 1, 2, and 8 with identical latent size (8) and seed (1194).
Writes to results/exp_a/:
    - metrics_table.csv / metrics_table.json / metrics_table.md
    - recon_<run>.png (originals on top, reconstructions on bottom)
    - samples_<run>.png (images sampled from the standard normal prior)
    - exp_a_comparison.png (recon, KL, and negative ELBO vs beta)

Run from the repository root:
    python experiments/exp_a.py
    python -m experiments.exp_a --quick
    python experiments/exp_a.py --stub
"""

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

# Allow running both `python experiments/exp_a.py` and `python -m experiments.exp_a`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from experiments.cde_common import (
    CLASS_NAMES,
    get_device,
    load_model,
    output_dir,
    set_seed,
)

DEFAULT_RUNS = ["R1_baseline", "R2_beta2", "R3_beta8"]


def get_validation_loader_and_fixed(batch_size=128, seed=1194, n_per_class=1, quick=False):
    """Return (val_loader, fixed_images, fixed_labels)."""
    try:
        from src.data import get_dataloaders, get_fixed_batch
    except ImportError:
        warnings.warn("src/data.py not available; using random stand-in images.")
        g = torch.Generator().manual_seed(seed)
        labels = torch.arange(10).repeat_interleave(n_per_class)
        images = torch.rand(len(labels), 1, 28, 28, generator=g)
        val_x = torch.rand(256, 1, 28, 28, generator=g)
        val_y = torch.arange(256) % 10
        dataset = torch.utils.data.TensorDataset(val_x, val_y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
        return loader, images, labels

    _, val_loader, _ = get_dataloaders(batch_size=batch_size, seed=seed, quick=quick)
    images, labels = get_fixed_batch(val_loader.dataset, n_per_class=n_per_class)
    return val_loader, images, labels


@torch.no_grad()
def evaluate_validation(model, loader, device):
    """Evaluate model on validation loader using the sum-then-mean rule.

    Returns dict with per-image averages:
        recon, kl, neg_elbo (beta=1), kl_per_dim (list[float]), num_images (int).
    """
    model.eval()
    total_recon = 0.0
    total_kl = 0.0
    total_kl_per_dim = None
    total_images = 0

    for x, _ in loader:
        x = x.to(device)
        batch_size = x.size(0)
        x_logits, mu, logvar = model(x)

        bce = F.binary_cross_entropy_with_logits(x_logits, x, reduction="none")
        recon_batch_sum = bce.flatten(start_dim=1).sum(dim=1).sum().item()

        kl_dims = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        kl_dims_sum = kl_dims.sum(dim=0)
        kl_batch_sum = kl_dims_sum.sum().item()

        total_recon += recon_batch_sum
        total_kl += kl_batch_sum
        if total_kl_per_dim is None:
            total_kl_per_dim = kl_dims_sum.detach().cpu()
        else:
            total_kl_per_dim += kl_dims_sum.detach().cpu()
        total_images += batch_size

    if total_images == 0:
        raise ValueError("Validation loader yielded zero images.")

    recon = total_recon / total_images
    kl = total_kl / total_images
    kl_per_dim = (total_kl_per_dim / total_images).tolist()

    return {
        "recon": recon,
        "kl": kl,
        "neg_elbo": recon + kl,
        "kl_per_dim": kl_per_dim,
        "num_images": total_images,
    }


@torch.no_grad()
def save_recon_grid(model, images, labels, path, device, title=None):
    """Save grid with originals on the top row and reconstructions on the bottom row."""
    model.eval()
    images_dev = images.to(device)
    x_logits, _, _ = model(images_dev)
    recons = torch.sigmoid(x_logits).cpu()
    originals = images.cpu()

    n = originals.size(0)
    fig, axes = plt.subplots(2, n, figsize=(max(1.25 * n, 8.0), 3.0), squeeze=False)
    for i in range(n):
        axes[0, i].imshow(originals[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_xticks([])
        axes[0, i].set_yticks([])
        lbl = int(labels[i])
        col_title = CLASS_NAMES[lbl] if 0 <= lbl < len(CLASS_NAMES) else str(lbl)
        axes[0, i].set_title(col_title, fontsize=8)

        axes[1, i].imshow(recons[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_xticks([])
        axes[1, i].set_yticks([])

    axes[0, 0].set_ylabel("Original", fontsize=9)
    axes[1, 0].set_ylabel("Recon", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def save_sample_grid(model, n, path, device, seed=1194, title=None):
    """Save n images sampled from the prior N(0, I) in a square-ish grid."""
    model.eval()
    set_seed(seed)
    samples = model.sample(n, device).cpu()

    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.3 * cols, 1.3 * rows + 0.5), squeeze=False)
    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        if idx < n:
            ax.imshow(samples[idx, 0], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_metrics_tables(rows, out_dir):
    """Write metrics_table.csv, metrics_table.md, and metrics_table.json."""
    fieldnames = [
        "run_name",
        "beta",
        "latent_dim",
        "seed",
        "recon",
        "kl",
        "neg_elbo",
        "stand_in_model",
    ]

    csv_path = out_dir / "metrics_table.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})

    md_lines = [
        "| Run | β | Latent | Seed | Recon (nats) | KL (nats) | Neg ELBO (nats) | Stand-in |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['run_name']} | {r['beta']:g} | {r['latent_dim']} | {r['seed']} "
            f"| {r['recon']:.2f} | {r['kl']:.2f} | {r['neg_elbo']:.2f} | {r['stand_in_model']} |"
        )
    md_path = out_dir / "metrics_table.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    json_path = out_dir / "metrics_table.json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    return csv_path, md_path, json_path


def print_table(rows):
    header = (
        f"{'Run':<14} {'beta':>6} {'latent':>7} {'seed':>6} "
        f"{'recon':>10} {'kl':>10} {'neg_elbo':>10} {'stand_in':>9}"
    )
    print("\nExperiment A — Validation Metrics (beta sweep, nats/image)")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['run_name']:<14} {r['beta']:>6g} {r['latent_dim']:>7d} {r['seed']:>6d} "
            f"{r['recon']:>10.2f} {r['kl']:>10.2f} {r['neg_elbo']:>10.2f} {str(r['stand_in_model']):>9}"
        )
    print()


def plot_beta_comparison(rows, path):
    """Plot recon, KL, and negative ELBO side by side across beta values."""
    ordered = sorted(rows, key=lambda r: r["beta"])
    labels = [f"{r['run_name']}\n(β={r['beta']:g})" for r in ordered]
    x = np.arange(len(ordered))
    metrics = [
        ("recon", "Reconstruction (nats/image)", "#1e73d4"),
        ("kl", "KL Divergence (nats/image)", "#f05b10"),
        ("neg_elbo", "Negative ELBO, β=1 (nats/image)", "#2a9d5c"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    for ax, (key, title, color) in zip(axes, metrics):
        vals = [r[key] for r in ordered]
        bars = ax.bar(x, vals, width=0.58, color=color, edgecolor="white", linewidth=1.2)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    tag = " (STAND-IN / UNTRAINED)" if any(r["stand_in_model"] for r in ordered) else ""
    fig.suptitle(f"Experiment A: β sweep validation metrics{tag}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Experiment A: beta sweep")
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--n-per-class", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1194)
    parser.add_argument("--quick", action="store_true", help="use the quick validation subset")
    parser.add_argument("--stub", action="store_true", help="force the stand-in model")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = get_device()
    out = output_dir("exp_a")

    val_loader, fixed_images, fixed_labels = get_validation_loader_and_fixed(
        batch_size=args.batch_size,
        seed=args.seed,
        n_per_class=args.n_per_class,
        quick=args.quick,
    )

    rows = []
    for run in args.runs:
        model, cfg, is_stub = load_model(run, device, use_stub=args.stub)
        metrics = evaluate_validation(model, val_loader, device)
        beta = float(cfg["beta"])
        latent_dim = int(cfg["latent_dim"])
        seed = int(cfg.get("seed", args.seed))

        tag = " (STAND-IN / UNTRAINED)" if is_stub else ""
        save_recon_grid(
            model,
            fixed_images,
            fixed_labels,
            out / f"recon_{run}.png",
            device,
            title=f"{run} (β={beta:g}, d={latent_dim}){tag} — originals (top) vs reconstructions (bottom)",
        )
        save_sample_grid(
            model,
            args.n_samples,
            out / f"samples_{run}.png",
            device,
            seed=args.seed,
            title=f"{run} (β={beta:g}, d={latent_dim}){tag} — prior samples",
        )

        rows.append(
            {
                "run_name": run,
                "beta": beta,
                "latent_dim": latent_dim,
                "seed": seed,
                "recon": round(metrics["recon"], 4),
                "kl": round(metrics["kl"], 4),
                "neg_elbo": round(metrics["neg_elbo"], 4),
                "kl_per_dim": [round(v, 4) for v in metrics["kl_per_dim"]],
                "num_images": metrics["num_images"],
                "device": str(device),
                "stand_in_model": is_stub,
            }
        )

    save_metrics_tables(rows, out)
    plot_beta_comparison(rows, out / "exp_a_comparison.png")
    print_table(rows)
    print(f"Saved Experiment A tables and figures to {out}")


if __name__ == "__main__":
    main()
