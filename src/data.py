from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms

# Repository root, found from this file's location
repo_root = Path(__file__).resolve().parent.parent
dataset_dir = repo_root / "dataset"
analysis_dir = repo_root / "results" / "data_analysis"

s = 1194                # s (seed) = Last four digits of smallest_ID of the group
VAL_SIZE = 5000

def download_fashion_mnist(data_dir=dataset_dir):
    train_set = datasets.FashionMNIST(root=data_dir, train=True, download=True)
    test_set = datasets.FashionMNIST(root=data_dir, train=False, download=True)
    return train_set, test_set

# Images preloaded as float tensors in [0, 1]
class TensorImageDataset(Dataset):
    def __init__(self, data, targets, classes):
        self.data, self.targets, self.classes = data, targets, classes

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.data[i], int(self.targets[i])

def to_tensor_dataset(raw_set, image_size=28):
    images = raw_set.data.float().div(255).unsqueeze(1)
    if image_size != 28:
        images = transforms.functional.resize(images, [image_size, image_size], antialias=True)
    return TensorImageDataset(images, raw_set.targets, raw_set.classes)

def split_train_val(train_set, val_size=VAL_SIZE, seed=s):
    generator = torch.Generator().manual_seed(seed)
    train_size = len(train_set) - val_size
    return random_split(train_set, [train_size, val_size], generator=generator)

def get_dataloaders(batch_size=128, image_size=28, split_seed=s, seed=s, quick=False, quick_size=5000):
    train_raw, test_raw = download_fashion_mnist()
    train_full = to_tensor_dataset(train_raw, image_size)
    test_set = to_tensor_dataset(test_raw, image_size)
    train_set, val_set = split_train_val(train_full, seed=split_seed)

    if quick:
        train_set = Subset(train_set, range(quick_size))
        val_set = Subset(val_set, range(quick_size // 5))
        test_set = Subset(test_set, range(quick_size * 2 // 5))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader

def get_labels(dataset):
    if isinstance(dataset, Subset):
        return get_labels(dataset.dataset)[torch.as_tensor(dataset.indices)]
    return dataset.targets

def get_images(dataset):
    if isinstance(dataset, Subset):
        return get_images(dataset.dataset)[torch.as_tensor(dataset.indices)]
    return dataset.data

def get_classes(dataset):
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset.classes

# Same validation images for every reconstruction grid
def get_fixed_batch(dataset, n_per_class=1):
    labels = get_labels(dataset)
    idx = torch.cat([torch.nonzero(labels == c).flatten()[:n_per_class]
                     for c in range(len(get_classes(dataset)))])
    images = torch.stack([dataset[int(i)][0] for i in idx])
    return images, labels[idx]

def save_figure(fig, name):
    analysis_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(analysis_dir / name, dpi=150, bbox_inches="tight")

def class_counts_table(train_set, val_set, test_set):
    classes = get_classes(train_set)
    splits = {"Train": train_set, "Validation": val_set, "Test": test_set}
    counts = {name: torch.bincount(get_labels(ds), minlength=len(classes)).tolist() for name, ds in splits.items()}
    print(f"{'Class':<16}{'Train':>16}{'Validation':>16}{'Test':>16}")
    for i, name in enumerate(classes):
        print(f"{name:<16}{counts['Train'][i]:>16}{counts['Validation'][i]:>16}{counts['Test'][i]:>16}")

def summarize_samples(dataset, rows):
    classes = get_classes(dataset)
    print(f"{'Index':<8}{'Label':<8}{'Class':<14}{'Shape':<14}{'Dtype':<16}{'Min':>6}{'Max':>8}{'Mean':>8}")
    for i in rows:
        image, label = dataset[i]
        print(f"{i:<8}{label:<8}{classes[label]:<14}{str(tuple(image.shape)):<14}{str(image.dtype):<16}"
              f"{image.min().item():>6.2f}{image.max().item():>8.4f}{image.mean().item():>8.4f}")

def base_indices(dataset):
    if isinstance(dataset, Subset):
        parent = base_indices(dataset.dataset)
        return [parent[i] for i in dataset.indices]
    return list(range(len(dataset)))

def image_hashes(dataset):
    return [x.numpy().tobytes() for x in get_images(dataset)]

def check_pipeline(train_loader, val_loader, test_loader):
    train_set, val_set, test_set = train_loader.dataset, val_loader.dataset, test_loader.dataset
    x, y = next(iter(train_loader))
    sets = {name: set(image_hashes(ds)) for name, ds in
            {"Train": train_set, "Validation": val_set, "Test": test_set}.items()}

    rows = [
        ("Train size (full: 55,000)", f"{len(train_set):,}"),
        ("Validation size (full: 5,000)", f"{len(val_set):,}"),
        ("Test size (full: 10,000)", f"{len(test_set):,}"),
        ("Batch shape", str(tuple(x.shape))),
        ("Pixel dtype", str(x.dtype)),
        ("Pixel range in [0, 1]", f"{x.min().item():.3f} to {x.max().item():.3f}"),
        ("Labels in 0 to 9", f"{int(y.min())} to {int(y.max())}"),
        ("Missing values in batch", int(torch.isnan(x).sum())),
        ("Train / validation index overlap",
         len(set(base_indices(train_set)) & set(base_indices(val_set)))),
        ("Train / validation duplicates", len(sets["Train"] & sets["Validation"])),
        ("Train / test duplicates", len(sets["Train"] & sets["Test"])),
    ]
    return rows

def show_samples(dataset, n_per_class=10):
    labels, classes = get_labels(dataset), get_classes(dataset)
    fig, axes = plt.subplots(n_per_class, len(classes), figsize=(12, 1.25 * n_per_class + 0.6))
    for c, name in enumerate(classes):
        idx = torch.nonzero(labels == c).flatten()[:n_per_class]
        for r, i in enumerate(idx):
            image, _ = dataset[int(i)]
            axes[r, c].imshow(image.squeeze(), cmap="gray", vmin=0, vmax=1)
            axes[r, c].axis("off")
        axes[0, c].set_title(name, fontsize=9, color="#191919")
    fig.suptitle("Fashion-MNIST samples by class", fontsize=12, color="#191919")
    fig.tight_layout()
    return fig

split_colors = {"Train": "#1e73d4", "Validation": "#f05b10", "Test": "#b8ac00"}

def plot_class_balance(train_set, val_set, test_set):
    splits = {"Train": train_set, "Validation": val_set, "Test": test_set}
    classes = get_classes(train_set)
    x = torch.arange(len(classes)).float()
    width = 0.27

    fig, ax = plt.subplots(figsize=(12, 4.5))
    for k, (name, ds) in enumerate(splits.items()):
        counts = torch.bincount(get_labels(ds), minlength=len(classes))
        share = 100 * counts / counts.sum()
        ax.bar(x + (k - 1) * width, share, width, color=split_colors[name],
               edgecolor="white", linewidth=2, label=f"{name} ({len(ds):,})", zorder=2)

    ax.axhline(10, color="#161515", linestyle="--", linewidth=1, zorder=3)
    ax.text(len(classes) - 0.5, 10.15, "10% (balanced)", ha="right", va="bottom", fontsize=9, color="#161515")

    ax.set_xticks(x, classes, rotation=30, ha="right", color="#191919")
    ax.set_ylabel("Share of split (%)", color="#161515")
    ax.set_ylim(0, 12)
    ax.set_title("Class balance across train, validation and test splits", loc="left", color="#191919")
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8, zorder=0)
    ax.tick_params(colors="#161515")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.legend(frameon=False, loc="lower right", labelcolor="#191919", ncol=3, bbox_to_anchor=(1, 1.0))
    fig.tight_layout()
    return fig

# Data overview and analysis: tables, checks and graphs
def data_overview():
    train_loader, val_loader, test_loader = get_dataloaders()

    class_counts_table(train_loader.dataset, val_loader.dataset, test_loader.dataset)

    n = len(train_loader.dataset)
    print("\nHead (First 5 training samples)")
    summarize_samples(train_loader.dataset, range(5))
    print("\nTail (Last 5 training samples)")
    summarize_samples(train_loader.dataset, range(n - 5, n))

    print(f"\n{'Property':<36}{'Value':>20}")
    for name, value in check_pipeline(train_loader, val_loader, test_loader):
        print(f"{name:<36}{str(value):>20}")

    save_figure(show_samples(train_loader.dataset), "class_samples.png")
    save_figure(plot_class_balance(train_loader.dataset, val_loader.dataset, test_loader.dataset), "class_balance.png")
    plt.close("all")
    print(f"\nGraphs saved to {analysis_dir}")

if __name__ == "__main__":
    data_overview()
