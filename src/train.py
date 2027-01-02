import argparse
import yaml

from src.data import get_dataloaders
from src.model import CNN_VAE
from src.loss import vae_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train the VAE")
    parser.add_argument("--config", required=True, help="Path to a YAML config")
    parser.add_argument("--quick", action="store_true", help="Short run for the demo")
    return parser.parse_args()


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    print("Config:", cfg)
    print("Quick mode:", args.quick)


if __name__ == "__main__":
    main()