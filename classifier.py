"""Attribute classifier: one small CNN, one head per factor of configurations.FACTORS.

It rejects generated images whose attributes differ from the requested sheet (step 6)
and it is the baseline and the metric of H1 / E1 / E2.
Train: uv run python classifier.py [--data mpi3d_real.npz] [--generated generated.npz]
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import configurations
import dataset

SHAPE = configurations.SHAPE

DATA = "/data/personal/datasets/mpi3d/mpi3d_real.npz"  # on a Spark, see data/MANIFEST.md
GENERATED = ""  # E2: .npz with images uint8 (N, 64, 64, 3) and configs int (N, 5)
GENERATED_SHARE = 0.25  # part of each batch drawn from the generated images
STEPS = 5000
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
SEED = 0
N_TEST = 2048  # held-out images used for the final accuracy


class Classifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3, stride=2, padding=1)
        self.heads = nn.Linear(128 * 4 * 4, sum(SHAPE))  # the five heads side by side

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = F.relu(self.conv1(images))  # (B, 32, 32, 32)
        x = F.relu(self.conv2(x))  # (B, 64, 16, 16)
        x = F.relu(self.conv3(x))  # (B, 128, 8, 8)
        x = F.relu(self.conv4(x))  # (B, 128, 4, 4)
        logits = self.heads(x.flatten(1))  # (B, 20)
        return logits.split(SHAPE, dim=1)  # five tensors (B, 6), (B, 6), (B, 2), (B, 3), (B, 3)


def loss(model: Classifier, images: torch.Tensor, configs: torch.Tensor) -> torch.Tensor:
    """Sum of the five cross-entropies; configs is int (B, 5)."""
    total = torch.zeros((), device=images.device)
    for i, logits in enumerate(model(images)):
        total = total + F.cross_entropy(logits, configs[:, i])
    return total


@torch.no_grad()
def predict(model: Classifier, images: torch.Tensor) -> torch.Tensor:
    return torch.stack([logits.argmax(dim=1) for logits in model(images)], dim=1)  # (B, 5)


def accuracy(model: Classifier, images: torch.Tensor, configs: torch.Tensor) -> torch.Tensor:
    return (predict(model, images) == configs).float().mean(dim=0)  # (5,), one per attribute


def check(model: Classifier, images: torch.Tensor, config: torch.Tensor) -> torch.Tensor:
    """True where the five predicted attributes equal config, which is (5,) or (B, 5)."""
    return (predict(model, images) == config).all(dim=1)  # (B,)


def batch(images, pool, n, rng, views=None) -> tuple[torch.Tensor, torch.Tensor]:
    """n random real images of configurations in pool, at arm positions in views (all if None)."""
    chosen = rng.choice(pool, n)
    if views is None:  # the draws of the classifier of the results, kept to reproduce it
        index = []
        for c in chosen:
            horizontal, vertical = rng.integers(dataset.N_POSITIONS, size=2)
            index.append(dataset.image_index(int(c), int(horizontal), int(vertical)))
    else:
        view = rng.choice(views, n)
        index = [int(c) * dataset.N_VIEWS + int(v) for c, v in zip(chosen, view, strict=True)]
    configs = torch.tensor([configurations.decode(int(c)) for c in chosen])  # (n, 5)
    return torch.as_tensor(dataset.normalize(images[index])), configs  # (n, 3, 64, 64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--generated", default=GENERATED)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    # judge: a measuring instrument only, never part of the pipeline. It sees every configuration,
    # the held-out ones included, and is tested on arm positions it has not seen.
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--out", default="checkpoints/classifier.pt")
    args = parser.parse_args()

    print(f"seed {args.seed}, held-out seed {dataset.HELD_OUT_SEED}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    images = dataset.load(args.data)  # (1036800, 64, 64, 3) uint8
    test_pool = np.asarray(dataset.held_out(dataset.HELD_OUT_SEED, dataset.N_HELD_OUT))
    train_pool = np.setdiff1d(np.arange(configurations.N_CONFIGS), test_pool)
    train_views, test_views = None, None
    if args.judge:
        train_pool = np.arange(configurations.N_CONFIGS)
        position = np.arange(dataset.N_VIEWS)
        unseen = (position // dataset.N_POSITIONS + position % dataset.N_POSITIONS) % 10 == 0
        train_views, test_views = position[~unseen], position[unseen]  # 1440 and 160 positions
    n_generated = 0
    if args.generated:
        generated = np.load(args.generated)
        n_generated = int(GENERATED_SHARE * args.batch_size)

    model = Classifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    for step in range(args.steps):
        x, y = batch(images, train_pool, args.batch_size - n_generated, rng, train_views)
        if n_generated:
            index = rng.integers(len(generated["images"]), size=n_generated)
            x = torch.cat([x, torch.as_tensor(dataset.normalize(generated["images"][index]))])
            y = torch.cat([y, torch.as_tensor(generated["configs"][index], dtype=torch.long)])
        value = loss(model, x.to(device), y.to(device))
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        if step % 100 == 0:
            print(f"step {step}: loss {value.item():.4f}")

    x, y = batch(images, test_pool, N_TEST, rng, test_views)
    held_out_accuracy = accuracy(model, x.to(device), y.to(device))
    for name, a in zip(configurations.FACTORS, held_out_accuracy.tolist(), strict=True):
        print(f"held-out accuracy {name}: {a:.3f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(model.state_dict(), args.out)
