import torch

from src.loss import vae_loss


def test_kl_is_zero_for_standard_normal():
    x = torch.rand(4, 1, 28, 28)
    zeros = torch.zeros(4, 8)
    _, _, kl, kl_dims = vae_loss(torch.zeros_like(x), x, zeros, zeros)
    assert kl.item() == 0.0
    assert torch.all(kl_dims == 0)


def test_loss_shapes():
    x = torch.rand(4, 1, 28, 28)
    mu, logvar = torch.randn(4, 2), torch.randn(4, 2)
    total, recon, kl, kl_dims = vae_loss(torch.randn_like(x), x, mu, logvar, beta=2.0)
    assert total.shape == recon.shape == kl.shape == ()
    assert kl_dims.shape == (2,)
    assert torch.isclose(total, recon + 2.0 * kl)


if __name__ == "__main__":
    test_kl_is_zero_for_standard_normal()
    test_loss_shapes()
    print("All loss tests passed")