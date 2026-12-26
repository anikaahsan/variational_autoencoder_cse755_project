# CSE 755 Group Project: Variational Autoencoder on Fashion-MNIST

### Demo video: (link to be added)

### Project Setup

- Install Python 3.11.
- Open Git Bash (on Windows) and run these commands:
   1. Download the project: `git clone https://github.com/anikaahsan/variational_autoencoder_cse755_project.git`
   2. Go into the project folder: `cd variational_autoencoder_cse755_project`
   3. Create a virtual environment: `py -3.11 -m venv .venv`
   4. Turn it on: `source .venv/Scripts/activate`
   5. Install the libraries to ensure the same setup: `pip install -r requirements.txt`
- Open any notebook (`.ipynb`) in VS Code and select the `.venv (Python 3.11)` kernel.

### Dataset

Fashion-MNIST (Xiao et al., 2017): 60,000 training and 10,000 test images, 28×28 grayscale, 10 clothing classes.

Source: https://github.com/zalandoresearch/fashion-mnist (downloaded by torchvision from Zalando's official site, fashion-mnist.s3-website.eu-central-1.amazonaws.com)

### Group Member Contribution

| # | Member Name | Student ID | GitHub Handle | Working Area |
|---|------|-----------|-----------------|------|
| 1 | Nafisa Khan | 1000058560 | https://github.com/NafisaKhan | Data and training |
| 2 | MD. Tamim | 1000060618 | https://github.com/mdtamim1001 | Loss and evaluation |
| 3 | Sourav Saha | 1000058428 | https://github.com/Saha-22 | Loss and evaluation |
| 4 | Nur A Marzan Dipro | 1000058287 | https://github.com/DiproHaque | Training loop and logging |
| 5 | Rafiur Rahman Shoishab | 1000060331 | https://github.com/rafi-shoishab | Reproducibility, repository and Experiment F (seeds) |
| 6 | Arindam Kundu Amit | 1000062120 | https://github.com/aamit-codingwhiz | Model (encoder, decoder, reparameterization) |
| 7 | Md Al Emran Hossain | 1000060366 | https://github.com/Emran144 | Experiments C (traversals), D (collapse) and E (KL-off) |
| 8 | Rafid Bin Bakhtiar | 22101856 | https://github.com/RafidBinBakhtiar | Experiments A (β sweep) and B (latent size) |
| 9 | Anika Ahsan | 18101194 | https://github.com/anikaahsan | ELBO derivation, implementation map and model |

### Settings from Student IDs

| Setting | Rule | Calculation | Value |
|---------|------|-------------|-------|
| Seed | The last four digits of the smallest student ID number in your group, read as a number called s. | Smallest ID is 18101194, so  s=1194 | 1194 |
| Small latent size | 2 if s is even, 3 if s is odd | 1194 is even | 2 |
| Large latent size | Take the remainder of s divided by 6: 0 gives 8, 1 gives 12, 2 gives 16, 3 gives 20, 4 gives 24, 5 gives 32 | 1194 ÷ 6=199, remainder 0 | 8 |
| β values | Take the remainder of s divided by 4: 0 gives 0.5, 1, 4; 1 gives 0.25, 1, 2; 2 gives 1, 2, 8; 3 gives 0.2, 1, 6 | 1194 ÷ 4=298, remainder 2 | 1, 2, 8 |
| Experiment F seed | s + 1 | 1194 + 1 | 1195 |

