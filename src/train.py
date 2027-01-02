import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data import get_dataloaders
from src.model import CNN_VAE
from src.loss import vae_loss

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the VAE")
    parser.add_argument("--config", required=True, help="Path to a YAML config")
    parser.add_argument("--quick", action="store_true", help="Short run for the demo")
    return parser.parse_args(argv)


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, beta, device, optimizer=None):
    # One pass over the loader; trains if an optimizer is given, else evaluates
    training = optimizer is not None
    model.train(training)
    sums = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    kl_dims_sum = torch.zeros(model.latent_dim)
    n_images = 0

    with torch.set_grad_enabled(training):
        for x, _ in loader:
            x = x.to(device)
            x_logits, mu, logvar = model(x)
            total, recon, kl, kl_dims = vae_loss(x_logits, x, mu, logvar, beta)

            if training:
                optimizer.zero_grad()
                total.backward()
                optimizer.step()

            # Weight by batch size so a smaller last batch counts correctly
            b = x.size(0)
            sums["loss"] += total.item() * b
            sums["recon"] += recon.item() * b
            sums["kl"] += kl.item() * b
            kl_dims_sum += kl_dims.detach().cpu() * b
            n_images += b

    metrics = {k: v / n_images for k, v in sums.items()}   # nats per image
    metrics["kl_per_dim"] = (kl_dims_sum / n_images).tolist()
    return metrics


def train(cfg, quick=False):
    set_seed(cfg["seed"])                  # before the model and the data
    device = get_device()
    epochs = 2 if quick else cfg["epochs"]
    run_name = cfg["run_name"] + ("_quick" if quick else "")
    out_dir = RESULTS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _ = get_dataloaders(
        batch_size=cfg["batch_size"], seed=cfg["seed"], quick=quick)
    model = CNN_VAE(latent_dim=cfg["latent_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    print(f"Run: {run_name} | device: {device} | epochs: {epochs} | "
          f"train images: {len(train_loader.dataset)} | val images: {len(val_loader.dataset)}")

    d = cfg["latent_dim"]
    header = (["epoch"]
              + [f"{s}_{k}" for s in ("train", "val") for k in ("loss", "recon", "kl")]
              + [f"{s}_kl_dim{i}" for s in ("train", "val") for i in range(d)])
    history = []
    start = time.time()

    with open(out_dir / "log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for epoch in range(1, epochs + 1):
            tr = run_epoch(model, train_loader, cfg["beta"], device, optimizer)
            va = run_epoch(model, val_loader, cfg["beta"], device)
            writer.writerow([epoch]
                            + [m[k] for m in (tr, va) for k in ("loss", "recon", "kl")]
                            + tr["kl_per_dim"] + va["kl_per_dim"])
            f.flush()
            history.append({"epoch": epoch, "train": tr, "val": va})
            print(f"Epoch {epoch:3d}/{epochs} | "
                  f"train loss {tr['loss']:.2f} (recon {tr['recon']:.2f}, KL {tr['kl']:.2f}) | "
                  f"val loss {va['loss']:.2f} (recon {va['recon']:.2f}, KL {va['kl']:.2f})")

    train_time = time.time() - start
    torch.save(model.state_dict(), out_dir / "model.pt")   # format Experiments C-E load

    summary = {"run_name": run_name, "config": cfg, "quick": quick, "epochs_run": epochs,
               "device": str(device), "train_time_sec": round(train_time, 1),
               "final_train": history[-1]["train"], "final_val": history[-1]["val"]}
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Done in {train_time:.1f} s. Saved log.csv, metrics.json and model.pt to {out_dir}")
    return history


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    print("Config:", cfg)
    train(cfg, quick=args.quick)


if __name__ == "__main__":
    main()