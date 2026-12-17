import numpy as np
import pytest
import torch

import classifier
from evaluate import features, frechet


def test_frechet_identical_samples_is_zero() -> None:
    a = np.random.default_rng(0).normal(size=(500, 8))
    assert frechet(a, a) == pytest.approx(0, abs=1e-6)


def test_frechet_shifted_gaussians() -> None:
    # identical covariances: the trace terms cancel, the distance is ||mu1 - mu2||^2
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20000, 4))
    b = a + np.array([1.0, 2.0, 0.0, -2.0])
    assert frechet(a, b) == pytest.approx(9.0, rel=1e-6)
    assert frechet(a, b) > 0


def test_frechet_scaled_covariance() -> None:
    # N(0, I) vs N(0, 4 I) in d = 3: Tr(I + 4I - 2 * 2I) = 3
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50000, 3))
    assert frechet(a, 2 * rng.normal(size=(50000, 3))) == pytest.approx(3.0, abs=0.1)


def test_frechet_rejects_mismatched_dimensions() -> None:
    with pytest.raises(ValueError, match="expected two samples"):
        frechet(np.zeros((10, 3)), np.zeros((10, 4)))


def test_features_shape() -> None:
    torch.manual_seed(0)
    model = classifier.Classifier().eval()
    out = features(model, torch.randn(3, 3, 64, 64))
    assert out.shape == (3, 128 * 4 * 4)
    assert (out >= 0).all()  # ReLU output
