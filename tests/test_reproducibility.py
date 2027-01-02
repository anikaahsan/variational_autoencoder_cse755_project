import torch
from torch.utils.data import DataLoader, TensorDataset

from src.model import CNN_VAE
from src.train import run_epoch, set_seed


def first_epoch_loss(seed):
    set_seed(seed)
    x = torch.rand(256, 1, 28, 28)
    y = torch.zeros(256, dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model = CNN_VAE(latent_dim=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    return run_epoch(model, loader, beta=1.0, device=torch.device("cpu"),
                     optimizer=optimizer)["loss"]


def test_same_seed_gives_same_first_epoch_loss():
    assert first_epoch_loss(1194) == first_epoch_loss(1194)