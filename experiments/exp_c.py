"""Experiment C: latent traversals.

Uses the larger-latent model (R1_baseline: beta = 1, latent 8, seed 1194).
Each chosen latent dimension is varied from -3 to +3 while all other
dimensions stay fixed at the encoding of one reference validation image.

Run from the repository root:
    python -m experiments.exp_c --run R1_baseline
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from experiments.cde_common import (CLASS_NAMES, get_device, get_validation_batch,
                                    load_model, output_dir, set_seed)


def kl_per_dim(mu, logvar):
    """Average KL of each latent dimension over a batch: [B, d] -> [d]."""
    return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean(dim=0)


@torch.no_grad()
def latent_traversal(model, z_base, dims, values):
    """Decode z_base with each dim in `dims` set to each value in `values`.

    Returns images [len(dims), len(values), 1, 28, 28] in [0, 1].
    """
    rows = []
    for d in dims:
        z = z_base.repeat(len(values), 1)
        z[:, d] = values
        rows.append(torch.sigmoid(model.decode(z)))
    return torch.stack(rows)


def plot_traversal(images, dims, values, kls, title):
    n_rows, n_cols = images.shape[:2]
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.1 * n_cols + 1.2, 1.1 * n_rows + 0.8),
                             squeeze=False)
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(images[r, c, 0].cpu(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{round(values[c], 1) + 0.0:+.1f}", fontsize=8)
        axes[r, 0].set_ylabel(f"z[{dims[r]}]\nKL {kls[r]:.2f}", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description="Experiment C: latent traversals")
    parser.add_argument("--run", default="R1_baseline")
    parser.add_argument("--dims", type=int, nargs="*", default=None,
                        help="latent dims to traverse (default: the most active ones)")
    parser.add_argument("--n-dims", type=int, default=3)
    parser.add_argument("--limit", type=float, default=3.0)
    parser.add_argument("--steps", type=int, default=11)
    parser.add_argument("--ref-class", type=int, default=0, help="class of the reference image")
    parser.add_argument("--seed", type=int, default=1194)
    parser.add_argument("--stub", action="store_true", help="force the stand-in model")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = get_device()
    model, cfg, is_stub = load_model(args.run, device, use_stub=args.stub)
    out = output_dir("exp_c")

    images, labels = get_validation_batch(n_per_class=10, seed=args.seed)
    images = images.to(device)
    with torch.no_grad():
        mu, logvar = model.encode(images)
    kls = kl_per_dim(mu, logvar).cpu()

    if args.dims:
        dims = args.dims
    else:
        dims = torch.argsort(kls, descending=True)[: args.n_dims].tolist()

    ref = int(torch.nonzero(labels == args.ref_class)[0])
    z_base = mu[ref : ref + 1]
    values = torch.linspace(-args.limit, args.limit, args.steps, device=device)

    grid = latent_traversal(model, z_base, dims, values)
    tag = " (STAND-IN MODEL)" if is_stub else ""
    title = (f"Latent traversals, {args.run}{tag}: reference = {CLASS_NAMES[args.ref_class]}, "
             f"each row varies one dimension from -{args.limit:g} to +{args.limit:g}")
    fig = plot_traversal(grid, dims, values.cpu().tolist(), kls[dims].tolist(), title)
    fig.savefig(out / "traversal.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {"run": args.run, "stand_in_model": is_stub, "latent_dim": cfg["latent_dim"],
               "traversed_dims": dims, "kl_per_dim": [round(v, 4) for v in kls.tolist()],
               "reference_class": CLASS_NAMES[args.ref_class], "values": values.cpu().tolist()}
    with open(out / "traversal.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out / 'traversal.png'} and traversal.json (dims {dims})")


if __name__ == "__main__":
    main()
