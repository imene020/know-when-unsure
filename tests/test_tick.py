import numpy as np
import torch
from tickunsure.synth import dataset, photo, SPECIES
from tickunsure.model import TickNet
from tickunsure.train import softmax, fit_temperature, ece, risk_coverage


def test_dataset_mix():
    X, y, q = dataset(200, 0, p_poor=0.3, p_decoy=0.2)
    assert X.shape == (200, 3, 64, 64) and 0 <= X.min() and X.max() <= 1
    assert 0.1 < (y == -1).mean() < 0.3 and 0.2 < q.mean() < 0.4
    assert set(y[y >= 0]) <= {0, 1, 2, 3}


def test_photos_vary():
    rng = np.random.default_rng(1)
    a, b = photo(rng, 0), photo(rng, 0)
    assert np.abs(a - b).mean() > 0.01


def test_model_heads():
    s, qh, t = TickNet()(torch.zeros(3, 3, 64, 64))
    assert s.shape == (3, 4) and qh.shape == (3,) and t.shape == (3,)


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(0); y = rng.integers(0, 4, 2000)
    z = rng.normal(0, 1, (2000, 4)); z[np.arange(2000), y] += 1.0; z *= 5       # overconfident logits
    T = fit_temperature(z, y)
    assert T > 1.5 and ece(softmax(z, T), y) < ece(softmax(z), y)


def test_risk_coverage():
    conf = np.array([0.9, 0.8, 0.7, 0.6]); correct = np.array([1, 1, 0, 0])
    aurc, sel = risk_coverage(conf, correct)
    assert 0 <= aurc <= 1 and sel == 2 / 3
