import torch
import torch.nn as nn


class CNN_VAE(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: [B, 1, 28, 28] -> [B, 64, 7, 7].
        self.encoder_net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.01),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.01),

            # Refine spatial features while preserving resolution.
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.01),
        )
        self.flatten = nn.Flatten()

        # Separate heads predict the mean and log-variance of q(z | x).
        self.mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.logvar = nn.Linear(64 * 7 * 7, latent_dim)

        self.fc_decode = nn.Linear(latent_dim, 64 * 7 * 7)

        # Decoder: [B, 64, 7, 7] -> [B, 1, 28, 28] logits.
        self.decoder_net = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
        )

    def encode(self, x):
        features = self.flatten(self.encoder_net(x))
        return self.mu(features), self.logvar(features)

    def reparameterize(self, mu, logvar):
        # Sample z = mu + sigma * epsilon while preserving gradients.
        standard_deviation = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(standard_deviation)
        return mu + epsilon * standard_deviation

    def decode(self, z):
        features = self.fc_decode(z)
        features = features.reshape(z.size(0), 64, 7, 7)
        return self.decoder_net(features)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_logits = self.decode(z)
        return x_logits, mu, logvar

    @torch.no_grad()
    def sample(self, n, device):
        # Draw latent vectors from the standard normal prior N(0, I).
        z = torch.randn(
            n, self.latent_dim, device=device, dtype=self.fc_decode.weight.dtype
        )
        # Convert logits to pixel probabilities only for generated images.
        return torch.sigmoid(self.decode(z))


# Optional smoke test: uncomment the block below and run python src/model.py.
# if __name__ == "__main__":
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     for latent_dim in (2, 8):
#         model = CNN_VAE(latent_dim).to(device).eval()
#         x = torch.rand(128, 1, 28, 28, device=device)

#         with torch.no_grad():
#             mu, logvar = model.encode(x)
#             z = model.reparameterize(mu, logvar)
#             logits = model.decode(z)
#             x_logits, forward_mu, forward_logvar = model(x)
#             samples = model.sample(16, device)

#         assert mu.shape == logvar.shape == z.shape == (128, latent_dim)
#         assert forward_mu.shape == forward_logvar.shape == (128, latent_dim)
#         assert logits.shape == x_logits.shape == x.shape
#         assert samples.shape == (16, 1, 28, 28)
#         assert torch.isfinite(x_logits).all()
#         assert ((samples >= 0) & (samples <= 1)).all()
#         print(f"PASS: latent_dim={latent_dim}, batch_size=128, device={device}")


# Example usage
# import torch
# from src.model import CNN_VAE

# model = CNN_VAE(latent_dim=8)
# x = torch.rand(128, 1, 28, 28)
# x_logits, mu, logvar = model(x)
# samples = model.sample(n=16, device="cpu")