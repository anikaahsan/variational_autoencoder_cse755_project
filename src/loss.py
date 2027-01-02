import torch.nn.functional as F


def reconstruction_loss(x_logits, x):
    # Bernoulli reconstruction term: sum over pixels, mean over the batch
    bce = F.binary_cross_entropy_with_logits(x_logits, x, reduction="none")
    return bce.flatten(start_dim=1).sum(dim=1).mean()





def kl_per_dimension(mu, logvar):
    """KL(q(z|x) || N(0, I)) for each latent dimension, mean over the batch."""
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    return kl.mean(dim=0)

