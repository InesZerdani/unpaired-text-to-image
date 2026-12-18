"""E1 baseline: the attribute classifier trained on real photos only, without generated images.

It reuses classifier.py unchanged, on the project's split: the 65 held-out configurations are
never trained on and make the test. Each seed gives the accuracy per attribute and "all" (the
five attributes right on the same image); the runs are appended to a CSV, then averaged.

Run from the repository root:
    python -m experiments.e1_baseline --data data/mpi3d_real.npz --seeds 0 1 2
"""

import argparse
import csv
import os
import time

import numpy as np
import torch

import classifier
import configurations
import dataset

STEPS = 50000  # as for the classifier of the results (README)
FACTORS = [*configurations.FACTORS, "all"]


def run(images: np.ndarray, seed: int, steps: int, device: str) -> dict[str, float]:
    """Train on the training configurations, test on held-out ones, as classifier.py does."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    test_pool = np.asarray(dataset.held_out(dataset.HELD_OUT_SEED, dataset.N_HELD_OUT))
    train_pool = np.setdiff1d(np.arange(configurations.N_CONFIGS), test_pool)

    model = classifier.Classifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=classifier.LEARNING_RATE)
    for step in range(steps):
        x, y = classifier.batch(images, train_pool, classifier.BATCH_SIZE, rng)
        loss = classifier.loss(model, x.to(device), y.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 1000 == 0:
            print(f"seed {seed}, step {step}: loss {loss.item():.4f}")

    x, y = classifier.batch(images, test_pool, classifier.N_TEST, rng)
    x, y = x.to(device), y.to(device)
    per_attribute = classifier.accuracy(model, x, y).tolist()
    all_right = classifier.check(model, x, y).float().mean().item()
    return dict(zip(FACTORS, [*per_attribute, all_right], strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=classifier.DATA)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--out", default="results/e1_baseline.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    images = dataset.load(args.data)  # (1036800, 64, 64, 3) uint8, read from disk
    new = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    n_test = classifier.N_TEST  # held-out images per seed
    results = []
    for seed in args.seeds:
        start = time.perf_counter()
        result = run(images, seed, args.steps, device)
        minutes = round((time.perf_counter() - start) / 60, 1)
        results.append(result)
        with open(args.out, "a", newline="") as file:
            writer = csv.writer(file)
            if new:
                writer.writerow(["seed", "steps", "factor", "accuracy", "n_images", "minutes"])
                new = False
            for factor, value in result.items():
                writer.writerow([seed, args.steps, factor, round(value, 4), n_test, minutes])
        print(f"seed {seed} done in {minutes} min, all five right: {result['all']:.3f}")

    print(f"\nheld-out accuracy over {len(results)} seed(s), {args.steps} steps:")
    for factor in FACTORS:
        values = np.array([r[factor] for r in results])
        spread = values.std(ddof=1) if len(values) > 1 else 0.0  # standard deviation over seeds
        print(f"  {factor:17s} {values.mean():.3f} ± {spread:.3f}")
