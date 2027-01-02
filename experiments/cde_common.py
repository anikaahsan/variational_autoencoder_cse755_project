"""Shared helpers for Experiments C, D and E.

Loads a run's config and trained model, picks the device, seeds everything,
and provides validation images. Falls back to stand-ins (with a warning)
while src/model.py, src/data.py or the trained runs are not available yet.
"""

import json
import random
import warnings
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
CONFIGS_DIR = REPO_ROOT / "configs"

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# Group settings (seed 1194, latent sizes 2 and 8, beta values 1, 2, 8).
# Used only if configs/<run>.json does not exist yet.
DEFAULT_RUNS = {
    "R1_baseline": {"beta": 1.0, "latent_dim": 8, "seed": 1194},
    "R2_beta2":    {"beta": 2.0, "latent_dim": 8, "seed": 1194},
    "R3_beta8":    {"beta": 8.0, "latent_dim": 8, "seed": 1194},
    "R4_latent2":  {"beta": 1.0, "latent_dim": 2, "seed": 1194},
    "R5_collapse": {"beta": 50.0, "latent_dim": 8, "seed": 1194},
    "R6_kloff":    {"beta": 0.0, "latent_dim": 8, "seed": 1194},
    "R7_seed1195": {"beta": 1.0, "latent_dim": 8, "seed": 1195},
}


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def output_dir(name):
    path = RESULTS_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_config(run):
    path = CONFIGS_DIR / f"{run}.json"
    if path.exists():
        with open(path) as f:
            cfg = json.load(f)
    elif run in DEFAULT_RUNS:
        warnings.warn(f"{path} not found; using built-in defaults for {run}.")
        cfg = dict(DEFAULT_RUNS[run])
    else:
        raise FileNotFoundError(f"No config for run '{run}' ({path}).")
    cfg.setdefault("run_name", run)
    return cfg


def _real_model_class():
    """Return the VAE class from src/model.py (named CNN_VAE or VAE), or None."""
    try:
        import src.model as model_module
    except ImportError:
        return None
    return getattr(model_module, "CNN_VAE", None) or getattr(model_module, "VAE", None)


def load_model(run, device, use_stub=False):
    """Return (model in eval mode, config, is_stub)."""
    cfg = load_config(run)
    latent_dim = cfg["latent_dim"]
    weights = RESULTS_DIR / run / "model.pt"

    if not use_stub:
        model_cls = _real_model_class()
        if model_cls is None:
            warnings.warn("src/model.py not available; using the stand-in model.")
        else:
            model = model_cls(latent_dim=latent_dim).to(device)
            if weights.exists():
                state = torch.load(weights, map_location=device, weights_only=True)
                model.load_state_dict(state)
                return model.eval(), cfg, False
            warnings.warn(f"{weights} not found; using an UNTRAINED real model.")
            return model.eval(), cfg, True

    from experiments.stub_model import StubVAE
    model = StubVAE(latent_dim=latent_dim).to(device)
    return model.eval(), cfg, True


def get_validation_batch(n_per_class=1, seed=1194):
    """Return (images [N,1,28,28] in [0,1], labels [N]) with n_per_class images of each class."""
    try:
        from src.data import get_dataloaders, get_fixed_batch
    except ImportError:
        warnings.warn("src/data.py not available; using random stand-in images.")
        g = torch.Generator().manual_seed(seed)
        labels = torch.arange(10).repeat_interleave(n_per_class)
        images = torch.rand(len(labels), 1, 28, 28, generator=g)
        return images, labels

    _, val_loader, _ = get_dataloaders(seed=seed)
    return get_fixed_batch(val_loader.dataset, n_per_class=n_per_class)
