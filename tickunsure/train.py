"""Training, temperature scaling, ensembles and the abstaining triage pipeline."""
import copy
import numpy as np
import torch
import torch.nn.functional as F
from .model import TickNet


def _augment(xb, rng):
    xb = xb.copy()
    for i in range(len(xb)):
        if rng.random() < 0.5:
            xb[i] = xb[i][:, :, ::-1]
        k = rng.integers(0, 4); xb[i] = np.rot90(xb[i], k, axes=(1, 2))
        xb[i] = np.clip(xb[i] * rng.uniform(0.85, 1.15), 0, 1)
    return np.ascontiguousarray(xb)


def train(X, y, q, triage=False, epochs=12, bs=64, seed=0, lr=2e-3):
    """triage=False: species head only, on tick images.  triage=True: all three heads
    (species loss only on good-quality tick images)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = TickNet(); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        m.train(); perm = rng.permutation(len(X))
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            xb = torch.from_numpy(_augment(X[idx], rng)); yb = torch.from_numpy(y[idx]); qb = torch.from_numpy(q[idx]).float()
            ls, lq, lt = m(xb)
            tick = yb >= 0; usable = tick & (qb == 0) if triage else tick
            loss = F.cross_entropy(ls[usable], yb[usable]) if usable.any() else 0 * ls.sum()
            if triage:
                loss = loss + F.binary_cross_entropy_with_logits(lq, qb) + F.binary_cross_entropy_with_logits(lt, tick.float())
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


@torch.no_grad()
def logits(m, X, bs=256):
    out = [m(torch.from_numpy(X[i:i + bs])) for i in range(0, len(X), bs)]
    return (torch.cat([o[0] for o in out]).numpy(), torch.sigmoid(torch.cat([o[1] for o in out])).numpy(),
            torch.sigmoid(torch.cat([o[2] for o in out])).numpy())


def softmax(z, T=1.0):
    z = z / T; z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(z, y):
    """Grid-search the temperature that minimises NLL on a labelled validation set."""
    Ts = np.exp(np.linspace(np.log(0.3), np.log(8), 80))
    nll = [-np.log(softmax(z, T)[np.arange(len(y)), y] + 1e-12).mean() for T in Ts]
    return float(Ts[int(np.argmin(nll))])


def ece(p, y, bins=15):
    conf = p.max(1); pred = p.argmax(1); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        s = (conf > a) & (conf <= b)
        if s.any():
            e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return float(e)


def risk_coverage(conf, correct):
    """Area under the risk–coverage curve (lower is better) and selective accuracy at 80% coverage."""
    o = np.argsort(-conf); c = correct[o].astype(float)
    risk = 1 - np.cumsum(c) / np.arange(1, len(c) + 1)
    k = int(0.8 * len(c))
    return float(risk.mean()), float(1 - risk[k - 1])
