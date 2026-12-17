"""Score generated images against a judge classifier and against real photos.

Reads the .npz of generate.py (images uint8 (N, 64, 64, 3), configs int (N, 5)) and reports
(1) attribute accuracy of the judge per factor, all five at once and per requested configuration,
(2) the same accuracy on real photos of the same configurations, at arm positions the judge did
not train on (the split of classifier.py --judge), (3) a Frechet distance to those photos in the
judge's feature space. Judge: classifier.py --judge. Frechet: Heusel et al. 2017, arXiv:1706.08500.
Run: uv run python evaluate.py generated.npz [--judge checkpoints/judge.pt] [--json scores.json]
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg

import classifier
import configurations
import dataset

DATA = "/data/personal/datasets/mpi3d/mpi3d_real.npz"  # on a Spark, see data/MANIFEST.md
BATCH_SIZE = 512
SEED = 0
N_WORST = 10


def features(model: classifier.Classifier, images: torch.Tensor) -> torch.Tensor:
    """Flattened conv4 activation, the layers of Classifier.forward without the heads."""
    x = F.relu(model.conv1(images))  # (B, 32, 32, 32)
    x = F.relu(model.conv2(x))  # (B, 64, 16, 16)
    x = F.relu(model.conv3(x))  # (B, 128, 8, 8)
    x = F.relu(model.conv4(x))  # (B, 128, 4, 4)
    return x.flatten(1)  # (B, 2048)


@torch.no_grad()
def run_judge(model, images: np.ndarray, device: str, batch_size: int):
    """Predicted attributes (N, 5) and features (N, 2048) of uint8 images (N, 64, 64, 3)."""
    predicted, feats = [], []
    for i in range(0, len(images), batch_size):
        x = torch.as_tensor(dataset.normalize(images[i : i + batch_size])).to(device)
        predicted.append(classifier.predict(model, x).cpu().numpy())
        feats.append(features(model, x).cpu().numpy().astype(np.float64))
    return np.concatenate(predicted), np.concatenate(feats)


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """||mu1 - mu2||^2 + Tr(S1 + S2 - 2 (S1 S2)^(1/2)) between two samples (n, d) and (m, d).

    This is FID computed in the judge's feature space, not Inception: the values are not
    comparable with published FIDs.
    """
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"expected two samples (n, d) and (m, d), got {a.shape} and {b.shape}")
    mu1, mu2 = a.mean(axis=0), b.mean(axis=0)  # (d,)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)  # (d, d)
    root = linalg.sqrtm(s1 @ s2).real  # the product has no exact real root when it is singular
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(root))


def report(name: str, right: np.ndarray) -> dict:
    """Print and return the per-factor and all-five accuracy of right, bool (N, 5)."""
    scores = dict(zip(configurations.FACTORS, right.mean(axis=0).tolist(), strict=True))
    for factor, a in scores.items():
        print(f"{name}, {factor}: {a:.3f}")
    scores["all_five"] = float(right.all(axis=1).mean())
    print(f"{name}, all five attributes: {scores['all_five']:.3f}")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("generated")
    parser.add_argument("--judge", default="checkpoints/judge.pt")
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--json", default="")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    print(f"seed {args.seed}, {vars(args)}")
    rng = np.random.default_rng(args.seed)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    file = np.load(args.generated)
    images, configs = file["images"], file["configs"]  # (N, 64, 64, 3) uint8, (N, 5)
    if images.shape[1:] != (64, 64, 3) or configs.shape != (len(images), len(configurations.SHAPE)):
        raise ValueError(f"{args.generated}: images {images.shape} and configs {configs.shape}")
    judge = classifier.Classifier()
    judge.load_state_dict(torch.load(args.judge, map_location="cpu"))
    judge = judge.eval().to(device)

    predicted, fake = run_judge(judge, images, device, args.batch_size)
    right = predicted == configs  # (N, 5)
    results = {"n_generated": len(images), "generated": report("generated images", right)}

    # per requested configuration
    index = np.array([configurations.encode(tuple(int(a) for a in c)) for c in configs])  # (N,)
    requested, inverse, count = np.unique(index, return_inverse=True, return_counts=True)
    per_config = np.stack([np.bincount(inverse, weights=right[:, k]) for k in range(5)], axis=1)
    per_config = per_config / count[:, None]  # (n_configs, 5) accuracy per factor
    exact = np.bincount(inverse, weights=right.all(axis=1)) / count  # (n_configs,)
    bins = {
        "below_0.5": int((exact < 0.5).sum()),
        "0.5_to_0.9": int(((exact >= 0.5) & (exact < 0.9)).sum()),
        "at_least_0.9": int((exact >= 0.9).sum()),
    }
    print(
        f"{len(requested)} configurations, all-five accuracy: "
        + ", ".join(f"{k} {v}" for k, v in bins.items())
    )
    worst = []
    for j in np.argsort(exact)[:N_WORST]:
        config = configurations.decode(int(requested[j]))
        errors = dict(
            zip(configurations.FACTORS, (1 - per_config[j]).round(3).tolist(), strict=True)
        )
        print(
            f"worst {configurations.caption(config)}: all-five {exact[j]:.3f}, error rates {errors}"
        )
        worst.append({"config": list(config), "all_five": float(exact[j]), "error_rates": errors})
    results["configurations"] = {"n": len(requested), **bins, "worst": worst}

    # real photos of the same configurations, at arm positions the judge did not train on
    position = np.arange(dataset.N_VIEWS)
    unseen = (position // dataset.N_POSITIONS + position % dataset.N_POSITIONS) % 10 == 0
    test_views = position[unseen]  # (160,)
    if 2 * count.max() > len(test_views):
        raise ValueError(
            f"{count.max()} images per configuration: two disjoint real draws need "
            f"{2 * count.max()} of the {len(test_views)} unseen views"
        )
    photos = dataset.load(args.data)  # (1036800, 64, 64, 3) memory-mapped
    rows_a, rows_b = [], []
    for c, n in zip(requested, count, strict=True):
        view = rng.choice(test_views, 2 * n, replace=False)  # the two halves are disjoint
        rows_a += (c * dataset.N_VIEWS + view[:n]).tolist()
        rows_b += (c * dataset.N_VIEWS + view[n:]).tolist()
    real_configs = np.repeat([configurations.decode(int(c)) for c in requested], count, axis=0)
    real_a = photos[np.sort(rows_a)]  # (N, 64, 64, 3)
    order = np.argsort(np.argsort(rows_a))  # back to the order of real_configs
    real_a = real_a[order]
    real_b = photos[np.sort(rows_b)]
    pred_a, feat_a = run_judge(judge, real_a, device, args.batch_size)
    _, feat_b = run_judge(judge, real_b, device, args.batch_size)
    results["real"] = report("real photos", pred_a == real_configs)

    results["frechet_generated_vs_real"] = frechet(fake, feat_a)
    results["frechet_real_vs_real"] = frechet(feat_a, feat_b)
    print(f"Frechet distance, generated vs real: {results['frechet_generated_vs_real']:.2f}")
    print(f"Frechet distance, real vs real (floor): {results['frechet_real_vs_real']:.2f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
