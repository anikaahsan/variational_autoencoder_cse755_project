"""Experiment B: latent size comparison (R4_latent2 vs R1_baseline).

Compares latent_dim = 2 (R4_latent2, beta = 1) against latent_dim = 8
(R1_baseline, beta = 1), both with seed 1194.
Writes to results/exp_b/:
    - metrics_table.csv / metrics_table.json / metrics_table.md
    - latent2_scatter.png (2-D scatter of posterior means colored by class)
    - recon_comparison.png (originals, latent-2 recons, latent-8 recons)
    - sample_comparison.png (prior samples from latent-2 vs latent-8)

Run from the repository root:
    python experiments/exp_b.py
    python -m experiments.exp_b --quick
    python experiments/exp_b.py --stub
"""

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

# Allow running both `python experiments/exp_b.py` and `python -m experiments.exp_b`.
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
def evaluate_validation(model, loader, device, collect_mu=False):
    """Evaluate model on validation loader using the sum-then-mean rule.

    Optionally returns posterior means (mu) and labels for 2-D latent plotting.
    """
    model.eval()
    total_recon = 0.0
    total_kl = 0.0
    total_kl_per_dim = None
    total_images = 0
    all_mu = []
    all_labels = []

    for x, y in loader:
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

        if collect_mu:
            all_mu.append(mu.detach().cpu())
            all_labels.append(y.detach().cpu() if torch.is_tensor(y) else torch.tensor(y))

    if total_images == 0:
        raise ValueError("Validation loader yielded zero images.")

    recon = total_recon / total_images
    kl = total_kl / total_images
    kl_per_dim = (total_kl_per_dim / total_images).tolist()

    result = {
        "recon": recon,
        "kl": kl,
        "neg_elbo": recon + kl,
        "kl_per_dim": kl_per_dim,
        "num_images": total_images,
    }
    if collect_mu:
        result["mu"] = torch.cat(all_mu, dim=0).numpy()
        result["labels"] = torch.cat(all_labels, dim=0).numpy()
    return result


def save_latent2_scatter(mu, labels, path, run_name, is_stub=False):
    """Plot 2-D scatter of posterior means colored by Fashion-MNIST class."""
    if mu.shape[1] != 2:
        raise ValueError(f"Expected latent_dim=2 for scatter plot, got {mu.shape[1]}.")

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for c in range(len(CLASS_NAMES)):
        mask = labels == c
        if np.any(mask):
            ax.scatter(
                mu[mask, 0],
                mu[mask, 1],
                s=12,
                alpha=0.65,
                color=cmap(c),
                label=CLASS_NAMES[c],
                edgecolors="none",
            )

    ax.set_xlabel("Posterior mean z[0]", fontsize=10)
    ax.set_ylabel("Posterior mean z[1]", fontsize=10)
    tag = " (STAND-IN / UNTRAINED)" if is_stub else ""
    ax.set_title(f"Experiment B: {run_name} posterior means colored by class{tag}", fontsize=11)
    ax.grid(color="#e7e7e7", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9, markerscale=1.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def save_recon_comparison(models_info, images, labels, path, device):
    """Compare originals against reconstructions from both latent sizes."""
    images_dev = images.to(device)
    originals = images.cpu()
    n = originals.size(0)

    recon_rows = [("Original", originals)]
    for run_name, latent_dim, model, _ in models_info:
        model.eval()
        x_logits, _, _ = model(images_dev)
        recon_rows.append((f"{run_name}\n(d={latent_dim})", torch.sigmoid(x_logits).cpu()))

    n_rows = len(recon_rows)
    fig, axes = plt.subplots(n_rows, n, figsize=(max(1.25 * n, 8.5), 1.45 * n_rows + 0.5), squeeze=False)
    for r, (row_label, imgs) in enumerate(recon_rows):
        for c in range(n):
            ax = axes[r, c]
            ax.imshow(imgs[c, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                lbl = int(labels[c])
                col_title = CLASS_NAMES[lbl] if 0 <= lbl < len(CLASS_NAMES) else str(lbl)
                ax.set_title(col_title, fontsize=8)
        axes[r, 0].set_ylabel(row_label, fontsize=8)

    tag = " (STAND-IN / UNTRAINED)" if any(m[3] for m in models_info) else ""
    fig.suptitle(f"Experiment B: reconstruction comparison (latent 2 vs latent 8){tag}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def save_sample_comparison(models_info, n, path, device, seed=1194):
    """Plot prior sample grids side by side for both latent sizes."""
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    n_models = len(models_info)

    fig = plt.figure(figsize=(1.15 * cols * n_models + 1.2, 1.15 * rows + 1.0))
    outer = fig.add_gridspec(1, n_models, wspace=0.18)

    for m_idx, (run_name, latent_dim, model, is_stub) in enumerate(models_info):
        model.eval()
        set_seed(seed)
        samples = model.sample(n, device).cpu()
        inner = outer[m_idx].subgridspec(rows, cols, wspace=0.05, hspace=0.05)

        for idx in range(rows * cols):
            ax = fig.add_subplot(inner[idx // cols, idx % cols])
            if idx < n:
                ax.imshow(samples[idx, 0], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")

        title_ax = fig.add_subplot(outer[m_idx])
        title_ax.axis("off")
        stub_note = " (untrained)" if is_stub else ""
        title_ax.set_title(f"{run_name} (d={latent_dim}){stub_note}", fontsize=10, pad=10)

    tag = " (STAND-IN / UNTRAINED)" if any(m[3] for m in models_info) else ""
    fig.suptitle(f"Experiment B: prior samples comparison (latent 2 vs latent 8){tag}", fontsize=11, y=1.02)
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
    print("\nExperiment B — Validation Metrics (latent size comparison, nats/image)")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['run_name']:<14} {r['beta']:>6g} {r['latent_dim']:>7d} {r['seed']:>6d} "
            f"{r['recon']:>10.2f} {r['kl']:>10.2f} {r['neg_elbo']:>10.2f} {str(r['stand_in_model']):>9}"
        )
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Experiment B: latent size comparison")
    parser.add_argument("--small-run", default="R4_latent2")
    parser.add_argument("--large-run", default="R1_baseline")
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--n-per-class", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1194)
    parser.add_argument("--quick", action="store_true", help="use the quick validation subset")
    parser.add_argument("--stub", action="store_true", help="force the stand-in model")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = get_device()
    out = output_dir("exp_b")

    val_loader, fixed_images, fixed_labels = get_validation_loader_and_fixed(
        batch_size=args.batch_size,
        seed=args.seed,
        n_per_class=args.n_per_class,
        quick=args.quick,
    )

    runs = [args.small_run, args.large_run]
    rows = []
    models_info = []

    for run in runs:
        model, cfg, is_stub = load_model(run, device, use_stub=args.stub)
        latent_dim = int(cfg["latent_dim"])
        beta = float(cfg["beta"])
        seed = int(cfg.get("seed", args.seed))
        is_small = run == args.small_run

        metrics = evaluate_validation(model, val_loader, device, collect_mu=is_small)
        if is_small:
            save_latent2_scatter(
                metrics["mu"],
                metrics["labels"],
                out / "latent2_scatter.png",
                run_name=run,
                is_stub=is_stub,
            )

        models_info.append((run, latent_dim, model, is_stub))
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

    save_recon_comparison(models_info, fixed_images, fixed_labels, out / "recon_comparison.png", device)
    save_sample_comparison(models_info, args.n_samples, out / "sample_comparison.png", device, seed=args.seed)
    save_metrics_tables(rows, out)
    print_table(rows)
    print(f"Saved Experiment B tables and figures to {out}")


if __name__ == "__main__":
    main()
