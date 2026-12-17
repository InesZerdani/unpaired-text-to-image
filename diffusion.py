"""Conditional diffusion model: DDPM with classifier-free guidance, for 64x64 images.

The condition is a vector (B, DIM): the embedding of the image by the frozen image JEPA
during training, a text embedding mapped into the image space at generation.
Sources: Ho, Jain & Abbeel 2020 (arXiv:2006.11239), Ho & Salimans 2022 (arXiv:2207.12598).
Train: uv run python diffusion.py [--data mpi3d_real.npz] [--steps 100000] [--channels 32]
       [--blocks 2 --attention --condition mean --schedule cosine] [--bf16] [--resume]
"""

import argparse
import copy
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import configurations
import dataset
import image_jepa

DIM = image_jepa.DIM

DATA = "/data/personal/datasets/mpi3d/mpi3d_real.npz"  # on a Spark, see data/MANIFEST.md
STEPS = 100_000  # hypothesis, not tuned
BATCH_SIZE = 128  # DDPM appendix B
LEARNING_RATE = 2e-4  # DDPM appendix B
SEED = 0
EMA = 0.9999  # decay of the averaged weights that are saved and sampled (DDPM appendix B)
DROP = 0.1  # probability of training without the condition (Ho & Salimans, section 4.2)
CHANNELS = 32
BLOCKS = 1  # residual blocks per resolution; DDPM appendix B has 2
WARMUP = 1000  # steps of linear warm-up with --schedule cosine

# Noise schedule of DDPM section 4. Index t = 0 .. T - 1 is step t + 1 of the paper.
T = 1000
BETAS = torch.linspace(1e-4, 0.02, T)  # (T,)
ALPHAS = 1 - BETAS
ALPHA_BARS = torch.cumprod(ALPHAS, dim=0)  # (T,)


class Block(nn.Module):
    """Residual block; the embedding of (t, condition) is added between its two convolutions."""

    def __init__(self, c_in: int, c_out: int, emb: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb, c_out)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))  # (B, c_out, H, W)
        h = h + self.emb(emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class Attention(nn.Module):
    """Self-attention over the pixels of a feature map; starts as the identity."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, height, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, -1).transpose(2, 3).unbind(1)
        h = F.scaled_dot_product_attention(q, k, v)  # (B, H * W, C)
        return x + self.out(h.transpose(1, 2).reshape(b, c, height, width))


# U-Net of DDPM appendix B. The default is cut down: one block per resolution, no self-attention.
class UNet(nn.Module):
    """Predicts the noise in x_t from t and the condition."""

    def __init__(
        self, channels: int = CHANNELS, blocks: int = BLOCKS, attention: bool = False
    ) -> None:
        super().__init__()
        emb = 4 * channels
        self.attention = attention
        # frequencies of the Transformer position embedding (Vaswani et al. 2017, section 3.5)
        freqs = 10000 ** (-torch.arange(0, channels, 2) / channels)  # (channels / 2,)
        self.register_buffer("freqs", freqs, persistent=False)
        self.time = nn.Sequential(nn.Linear(channels, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.cond = nn.Sequential(nn.Linear(DIM, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.null = nn.Parameter(torch.zeros(DIM))  # learned stand-in for "no condition"
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        c = channels
        for w in [channels, 2 * channels, 4 * channels, 8 * channels]:  # at 64, 32, 16, 8 pixels
            self.down.append(Block(c, w, emb))
            self.up.insert(0, Block(2 * w, c, emb))  # its input is the upsampled map and the skip
            c = w
        self.middle = Block(c, c, emb)
        # blocks beyond the first of each resolution, in the order of down and of up; separate
        # modules so that the state_dict of a one-block model does not change
        widths = [channels, 2 * channels, 4 * channels, 8 * channels]
        self.more_down = nn.ModuleList(
            nn.ModuleList(Block(w, w, emb) for _ in range(blocks - 1)) for w in widths
        )
        self.more_up = nn.ModuleList(
            nn.ModuleList(
                Block(up.conv1.out_channels, up.conv1.out_channels, emb) for _ in range(blocks - 1)
            )
            for up in self.up
        )
        if attention:  # at 16 pixels, down and up, and after the middle block (DDPM appendix B)
            self.attn_down = Attention(4 * channels)
            self.attn_up = Attention(self.up[1].conv1.out_channels)
            self.attn_middle = Attention(c)
        self.out = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(), nn.Conv2d(channels, 3, 3, padding=1)
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        # x is (B, 3, 64, 64), t is (B,) int in [0, T - 1], condition is (B, DIM)
        angles = t[:, None] * self.freqs  # (B, C / 2)
        emb = self.time(torch.cat([angles.sin(), angles.cos()], dim=1))  # (B, 4C)
        emb = emb + self.cond(condition)
        h = self.stem(x)  # (B, C, 64, 64)
        skips = []
        for i, block in enumerate(self.down):
            h = block(h, emb)
            for extra in self.more_down[i]:
                h = extra(h, emb)
            if self.attention and i == 2:  # 16 pixels
                h = self.attn_down(h)
            skips.append(h)  # (B, C, 64, 64), (B, 2C, 32, 32), (B, 4C, 16, 16), (B, 8C, 8, 8)
            h = F.avg_pool2d(h, 2)
        h = self.middle(h, emb)  # (B, 8C, 4, 4)
        if self.attention:
            h = self.attn_middle(h)
        for i, block in enumerate(self.up):
            h = F.interpolate(h, scale_factor=2)  # nearest neighbour
            h = block(torch.cat([h, skips.pop()], dim=1), emb)
            for extra in self.more_up[i]:
                h = extra(h, emb)
            if self.attention and i == 1:  # 16 pixels
                h = self.attn_up(h)
        return self.out(h)  # (B, 3, 64, 64)


def load(path: str | os.PathLike) -> UNet:
    """Model of a checkpoint; its size and architecture are read in the weights."""
    state = torch.load(path, map_location="cpu")
    channels = state["stem.weight"].shape[0]
    blocks = 1 + sum(
        key.startswith("more_down.0.") and key.endswith("conv1.weight") for key in state
    )
    model = UNet(channels, blocks, "attn_middle.qkv.weight" in state)
    model.load_state_dict(state)
    return model.eval()


def diffuse(images: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """x_t from x_0 in one step: q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I), DDPM eq. 4."""
    abar = ALPHA_BARS.to(images.device)[t][:, None, None, None]  # (B, 1, 1, 1)
    return abar.sqrt() * images + (1 - abar).sqrt() * eps


def loss(
    model: UNet, images: torch.Tensor, condition: torch.Tensor, drop: float = DROP
) -> torch.Tensor:
    """DDPM Algorithm 1, with the condition dropped as in Ho & Salimans Algorithm 1."""
    b = images.shape[0]  # images is (B, 3, 64, 64) in [-1, 1], condition is (B, DIM)
    t = torch.randint(T, (b,), device=images.device)
    eps = torch.randn_like(images)
    dropped = torch.rand(b, device=images.device) < drop  # (B,)
    condition = torch.where(dropped[:, None], model.null, condition)
    return F.mse_loss(model(diffuse(images, t, eps), t, condition), eps)


def guided(
    model: UNet, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor, guidance: float
) -> torch.Tensor:
    """Guided noise, Ho & Salimans eq. 6; the conditional and null passes share one batch."""
    null = model.null.expand(x.shape[0], -1)
    eps_cond, eps_null = model(
        torch.cat([x, x]), torch.cat([t, t]), torch.cat([condition, null])
    ).chunk(2)
    return (1 + guidance) * eps_cond - guidance * eps_null  # (B, 3, 64, 64)


@torch.no_grad()
def sample(
    model: UNet, condition: torch.Tensor, guidance: float, steps: int | None = None
) -> torch.Tensor:
    """DDPM Algorithm 2 with sigma_t^2 = beta_t when steps is None, else deterministic DDIM.

    DDIM (Song, Meng & Ermon 2020, arXiv:2010.02502, eq. 12 with sigma = 0) visits `steps`
    evenly spaced steps of the same trained model. guidance = 0 is plain conditional sampling.
    """
    b = condition.shape[0]  # condition is (B, DIM)
    x = torch.randn(b, 3, 64, 64, device=condition.device)
    if steps is None:
        for i in reversed(range(T)):
            eps = guided(model, x, torch.full((b,), i, device=x.device), condition, guidance)
            z = torch.randn_like(x) if i > 0 else torch.zeros_like(x)
            mean = (x - BETAS[i] / (1 - ALPHA_BARS[i]).sqrt() * eps) / ALPHAS[i].sqrt()
            x = mean + BETAS[i].sqrt() * z
        return x.clamp(-1, 1)  # (B, 3, 64, 64)
    if not 1 <= steps <= T:
        raise ValueError(f"steps = {steps} is outside [1, {T}]")
    times = torch.linspace(T - 1, 0, steps).round().long().tolist()
    for i, now in enumerate(times):
        eps = guided(model, x, torch.full((b,), now, device=x.device), condition, guidance)
        a = ALPHA_BARS[now]
        x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
        # the noise that goes with the clamped x0; with the old eps the images drift to white
        eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
        before = ALPHA_BARS[times[i + 1]] if i + 1 < steps else torch.tensor(1.0)
        x = before.sqrt() * x0 + (1 - before).sqrt() * eps
    return x.clamp(-1, 1)  # (B, 3, 64, 64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--drop", type=float, default=DROP)
    parser.add_argument("--channels", type=int, default=CHANNELS)
    parser.add_argument("--blocks", type=int, default=BLOCKS)
    parser.add_argument("--attention", action="store_true")
    # image: the embedding of the photo itself; mean: the one of its configuration, the kind of
    # condition that generate.py gives
    parser.add_argument("--condition", choices=["image", "mean"], default="image")
    parser.add_argument("--schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--resume", action="store_true", help="continue from <out>_state.pt")
    # mixed precision: bfloat16 activations, float32 weights, optimizer and EMA
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--out", default="checkpoints/diffusion.pt")
    args = parser.parse_args()

    print(f"seed {args.seed}, held-out seed {dataset.HELD_OUT_SEED}, {vars(args)}", flush=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    images = dataset.load(args.data)  # (1036800, 64, 64, 3) uint8
    test_pool = dataset.held_out(dataset.HELD_OUT_SEED, dataset.N_HELD_OUT)
    train_pool = np.setdiff1d(np.arange(configurations.N_CONFIGS), test_pool)
    encoder = image_jepa.Encoder().to(device)
    encoder.load_state_dict(torch.load("checkpoints/image_jepa.pt", map_location=device))
    encoder.eval()
    if args.condition == "mean":
        table = torch.tensor(image_jepa.embed_all(encoder, images), dtype=torch.float32)
        table = table.to(device)  # (N_CONFIGS, DIM)

    model = UNet(args.channels, args.blocks, args.attention).to(device)
    average = copy.deepcopy(model)  # exponential moving average of the weights
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    os.makedirs("checkpoints", exist_ok=True)
    state_path = args.out.removesuffix(".pt") + "_state.pt"
    first = 0
    if args.resume:
        state = torch.load(state_path, map_location=device)
        model.load_state_dict(state["model"])
        average.load_state_dict(state["average"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        rng.bit_generator.state = state["numpy_rng"]
        first = state["step"] + 1
        print(f"resumed from {state_path} at step {first}", flush=True)
    for step in range(first, args.steps):
        if args.schedule == "cosine":
            decay = 0.5 * (1 + math.cos(math.pi * step / args.steps))
            optimizer.param_groups[0]["lr"] = (
                args.learning_rate * min((step + 1) / WARMUP, 1) * decay
            )
        configs = rng.choice(train_pool, args.batch_size)
        index = []
        for c in configs:
            horizontal, vertical = rng.integers(dataset.N_POSITIONS, size=2)
            index.append(dataset.image_index(int(c), int(horizontal), int(vertical)))
        x = torch.as_tensor(dataset.normalize(images[index])).to(device)  # (B, 3, 64, 64)
        with torch.no_grad():
            # (B, DIM)
            condition = table[configs] if args.condition == "mean" else encoder(x)
        with torch.autocast(device, torch.bfloat16, enabled=args.bf16):
            value = loss(model, x, condition, args.drop)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        with torch.no_grad():
            for a, w in zip(average.parameters(), model.parameters(), strict=True):
                a.lerp_(w, 1 - EMA)
        if step % 100 == 0:
            print(f"step {step}: loss {value.item():.4f}", flush=True)
        if step % 1000 == 0 or step == args.steps - 1:
            torch.save(average.state_dict(), args.out)
            state = {
                "step": step,
                "model": model.state_dict(),
                "average": average.state_dict(),
                "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                "numpy_rng": rng.bit_generator.state,
            }
            torch.save(state, state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)  # never a half-written state
