"""Stand-in VAE with the agreed interface.

Used by the Experiment C/D/E scripts only until src/model.py is merged.
It has the same methods and output shapes as the real model, so the
experiment code does not change when the real model arrives.
"""

import torch
from torch import nn


class StubVAE(nn.Module):
    def __init__(self, latent_dim: int = 8):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Linear(28 * 28, 2 * latent_dim)
        self.dec = nn.Linear(latent_dim, 28 * 28)

    def encode(self, x):
        """[B, 1, 28, 28] -> mu [B, d], logvar [B, d]"""
        mu, logvar = self.enc(x.flatten(1)).chunk(2, dim=1)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """z = mu + sigma * eps, eps ~ N(0, I)"""
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def decode(self, z):
        """[B, d] -> logits [B, 1, 28, 28]"""
        return self.dec(z).view(-1, 1, 28, 28)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    @torch.no_grad()
    def sample(self, n, device="cpu"):
        """Draw z ~ N(0, I) and decode to images in [0, 1]."""
        z = torch.randn(n, self.latent_dim, device=device)
        return torch.sigmoid(self.decode(z))
