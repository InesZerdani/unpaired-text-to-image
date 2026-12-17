"""End to end: text sheets -> images, with no annotated pair beyond a few anchors.

Aligns the two JEPAs on the training configurations (alignment.py), maps the text embedding of
each requested sheet into the image space (mapping.py), samples the diffusion model and checks
the images with the attribute classifier. By default the sheets are the held-out
configurations, which no model has seen. The .npz it writes is the --generated input of
classifier.py (E2).
Run: uv run python generate.py [--n 16] [--guidance 2.0] [--steps 100] [--oracle]
     [--agree checkpoints/text_jepa_0.pt]
     [--judge classifier.pt] [--out generated.npz]
"""

import argparse
import time

import numpy as np
import torch

import alignment
import classifier
import configurations
import dataset
import diffusion
import image_jepa
import mapping
import text_jepa

N_CONFIGS = configurations.N_CONFIGS

DATA = "/data/personal/datasets/mpi3d/mpi3d_real.npz"  # on a Spark, see data/MANIFEST.md
N = 16  # images per sheet
GUIDANCE = 2.0
ANCHORS = 18  # images labelled by hand, three bases (see control.py)
BATCH_SIZE = 256
SEED = 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--n", type=int, default=N)
    parser.add_argument("--guidance", type=float, default=GUIDANCE)
    parser.add_argument("--anchors", type=int, default=ANCHORS)
    parser.add_argument("--text", default="checkpoints/text_jepa.pt")
    # second text encoder (another seed): fit the map only on the pairs that both encoders find
    parser.add_argument("--agree", default="")
    parser.add_argument("--diffusion", default="checkpoints/diffusion.pt")
    # DDIM steps; none is the 1000-step DDPM chain of the results
    parser.add_argument("--steps", type=int, default=None)
    # condition on the image embedding of the requested configuration itself: no text, no
    # alignment, no map. It measures the diffusion model alone (the bound of the pipeline).
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--judge", default="checkpoints/classifier.pt")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default="generated.npz")
    args = parser.parse_args()

    print(f"seed {args.seed}, held-out seed {dataset.HELD_OUT_SEED}, {vars(args)}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    models = {}
    for name, model, path in [
        ("text", text_jepa.Encoder(), args.text),
        ("image", image_jepa.Encoder(), "checkpoints/image_jepa.pt"),
        ("classifier", classifier.Classifier(), args.judge),
    ]:
        model.load_state_dict(torch.load(path, map_location="cpu"))
        models[name] = model.eval().to(device)
    models["diffusion"] = diffusion.load(args.diffusion).to(device)

    test_pool = dataset.held_out(dataset.HELD_OUT_SEED, dataset.N_HELD_OUT)
    train_pool = np.setdiff1d(np.arange(N_CONFIGS), test_pool)
    text = text_jepa.embed_all(models["text"])  # (N_CONFIGS, DIM)
    image = image_jepa.embed_all(models["image"], dataset.load(args.data))  # (N_CONFIGS, DIM)

    # alignment on the training configurations; the pipeline does not know which image
    # cluster is which sheet, so the image rows are shuffled before the matching
    truth = rng.permutation(len(train_pool))  # image row i <-> text row truth[i]
    shuffled = image[train_pool][truth]
    row = {int(c): i for i, c in enumerate(train_pool)}  # configuration -> row
    labelled = []  # text rows
    while len(labelled) < args.anchors:
        group = [int(c) for c in alignment.base_anchors(6, rng)]
        if all(c in row for c in group):  # a whole group in the training pool
            labelled += [row[c] for c in group if row[c] not in labelled]
    labelled = np.array(labelled[: args.anchors], dtype=int)
    anchors = np.stack([np.argsort(truth)[labelled], labelled], axis=1)  # (m, 2) image, text
    perm = alignment.match(
        alignment.whiten(shuffled), alignment.whiten(text[train_pool]), anchors, rng
    )
    print(f"{len(anchors)} anchors: {np.mean(perm == truth):.1%} of the configurations matched")
    keep = np.full(len(perm), True)  # (N,) the pairs the map is fitted on
    if args.agree:
        other = text_jepa.Encoder()
        other.load_state_dict(torch.load(args.agree, map_location="cpu"))
        other_text = text_jepa.embed_all(other.eval().to(device))[train_pool]  # (N, DIM)
        keep = perm == alignment.match(
            alignment.whiten(shuffled), alignment.whiten(other_text), anchors, rng
        )
        right_pairs = np.mean(perm[keep] == truth[keep])
        print(f"both text encoders agree on {keep.sum()} pairs: {right_pairs:.1%} are right")
    to_image = mapping.fit(text[train_pool][perm[keep]], shuffled[keep], args.seed)

    sheets = np.repeat(test_pool, args.n)  # (len(test_pool) * n,) configuration indices
    with torch.no_grad():
        conditions = to_image(torch.tensor(text[sheets], dtype=torch.float32))  # (B, DIM)
    if args.oracle:
        conditions = torch.tensor(image[sheets], dtype=torch.float32)  # (B, DIM)
    configs = np.array([configurations.decode(i) for i in sheets])  # (B, 5)
    images, right = [], []
    start = time.time()
    for i in range(0, len(sheets), BATCH_SIZE):
        condition = conditions[i : i + BATCH_SIZE].to(device)
        x = diffusion.sample(models["diffusion"], condition, args.guidance, args.steps)
        found = classifier.predict(models["classifier"], x).cpu().numpy()  # (b, 5)
        right.append(found == configs[i : i + BATCH_SIZE])
        images.append(dataset.denormalize(x.cpu().numpy()))  # (b, 64, 64, 3) uint8
    seconds = time.time() - start
    right = np.concatenate(right)  # (B, 5)
    print(f"{len(sheets)} images in {seconds:.0f} s, {seconds / len(sheets) * 16:.1f} s per 16")
    for name, a in zip(configurations.FACTORS, right.mean(axis=0), strict=True):
        print(f"generated images, {name} as on the sheet: {a:.3f}")
    print(f"generated images, all five attributes: {right.all(axis=1).mean():.3f}")
    np.savez(args.out, images=np.concatenate(images), configs=configs)
