import pytest
import torch

import diffusion
from diffusion import DIM, T, UNet, diffuse, loss, sample


def test_unet_shape_and_size() -> None:
    torch.manual_seed(0)
    model = UNet(channels=8)
    x, t, condition = torch.randn(2, 3, 64, 64), torch.tensor([0, T - 1]), torch.randn(2, DIM)
    eps = model(x, t, condition)
    assert eps.shape == x.shape
    assert not torch.equal(eps, model(x, t, model.null.expand(2, -1)))  # the condition is used
    n_params = sum(p.numel() for p in UNet().parameters())
    assert 1e6 < n_params < 8e6, n_params  # the project note announces 1 to 8 M parameters


def test_diffuse_variance() -> None:
    torch.manual_seed(0)
    images = torch.ones(16, 3, 64, 64)
    eps = torch.randn_like(images)
    first = diffuse(images, torch.zeros(16, dtype=torch.long), eps)
    last = diffuse(images, torch.full((16,), T - 1), eps)
    assert first.mean().item() == pytest.approx(1, abs=1e-3)  # the image is almost intact
    assert first.var().item() == pytest.approx(1e-4, rel=0.05)  # beta_1
    assert last.mean().item() == pytest.approx(0, abs=0.02)  # the image is gone
    assert last.var().item() == pytest.approx(1, abs=0.02)  # x_T is close to N(0, I)


def test_loss_decreases() -> None:
    torch.manual_seed(0)
    model = UNet(channels=8)
    images, condition = torch.rand(4, 3, 64, 64) * 2 - 1, torch.randn(4, DIM)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    values = []
    for _ in range(5):
        torch.manual_seed(0)  # same t, noise and dropped conditions at every step
        value = loss(model, images, condition, drop=0.5)
        optimizer.zero_grad()
        value.backward()
        optimizer.step()
        values.append(value.item())
    assert all(torch.isfinite(torch.tensor(values))), values
    assert values[-1] < values[0], values


def test_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    monkeypatch.setattr(diffusion, "T", 3)  # last 3 steps of the chain only: a shape check
    images = sample(UNet(channels=8), torch.randn(2, DIM), guidance=2.0)
    assert images.shape == (2, 3, 64, 64)
    assert torch.isfinite(images).all()
    assert images.min() >= -1 and images.max() <= 1


def test_ddim_is_deterministic() -> None:
    model, condition = UNet(channels=8).eval(), torch.randn(2, DIM)
    torch.manual_seed(0)
    first = sample(model, condition, guidance=2.0, steps=4)
    torch.manual_seed(0)
    second = sample(model, condition, guidance=2.0, steps=4)
    assert first.shape == (2, 3, 64, 64)
    assert torch.equal(first, second)  # the only randomness is the starting noise
    assert first.min() >= -1 and first.max() <= 1


def test_ddim_moves_little_between_adjacent_steps(monkeypatch) -> None:
    """Also when x0 is clamped: the noise has to be recomputed from the clamped x0."""
    seen = []

    def no_noise(model, x, t, condition, guidance):  # x0 = x / sqrt(a), far outside [-1, 1]
        seen.append(x)
        return torch.zeros_like(x)

    monkeypatch.setattr(diffusion, "guided", no_noise)
    torch.manual_seed(0)
    sample(None, torch.zeros(2, DIM), guidance=0.0, steps=T)
    assert (seen[1] - seen[0]).abs().max() < 0.05


def test_two_blocks_and_attention(tmp_path) -> None:
    torch.manual_seed(0)
    model = UNet(8, blocks=2, attention=True)
    assert model(
        torch.randn(2, 3, 64, 64), torch.tensor([0, T - 1]), torch.randn(2, DIM)
    ).shape == (
        2,
        3,
        64,
        64,
    )
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    loaded = diffusion.load(path)  # the architecture is read in the weights
    assert loaded.attention and len(loaded.more_down[0]) == 1
    x, t, condition = torch.randn(2, 3, 64, 64), torch.tensor([1, 2]), torch.randn(2, DIM)
    assert torch.equal(model.eval()(x, t, condition), loaded(x, t, condition))


def test_default_model_keeps_its_keys() -> None:
    # the checkpoints of the results must stay readable
    assert not [k for k in UNet(8).state_dict() if k.startswith(("more_", "attn_"))]
