"""Procedural 'citizen-science' tick photos with known species, image quality and non-tick decoys.

Species (simplified, illustrative morphology, not a field guide):
  0 Ixodes ricinus         - small, dark red-brown body, plain black scutum, long mouthparts
  1 Dermacentor reticulatus - larger, ornate scutum (pale enamel marbling), short mouthparts
  2 Hyalomma marginatum     - large, brown, conspicuously banded (striped) legs
  3 Ixodes engorged         - swollen grey-beige body, small scutum (a fed I. ricinus female)
Photos vary in background (skin, fabric, paper, grass), scale, rotation, lighting, focus, motion blur,
JPEG compression and partial occlusion. Decoys: seeds, lint, crumbs and spiders (8 legs, no scutum).
"""
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SPECIES = ["Ixodes ricinus", "Dermacentor reticulatus", "Hyalomma marginatum", "Ixodes (engorged)"]
SIZE = 64


def _bg(rng, s):
    kind = rng.integers(0, 4)
    base = {0: (205, 160, 135), 1: (90, 95, 120), 2: (235, 232, 222), 3: (90, 130, 70)}[kind]
    a = np.ones((s, s, 3)) * np.array(base) + rng.normal(0, 8, (s, s, 3))
    if kind == 1:  # fabric weave
        yy, xx = np.mgrid[:s, :s]; a += 10 * np.sin(xx * 1.3)[..., None] * np.sin(yy * 1.3)[..., None]
    if kind == 3:  # grass blades
        for _ in range(8):
            x = rng.integers(0, s); a[:, max(0, x - 1):x + 1] += np.array([-20, 30, -10])
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _legs(d, cx, cy, rx, ry, rng, colour, banded=False, n=8, length=1.6):
    for i in range(n):
        side = -1 if i < n // 2 else 1
        k = i % (n // 2)
        ang = np.deg2rad(-60 + 40 * k + rng.normal(0, 6)) * side + (0 if side > 0 else np.pi)
        x0, y0 = cx + 0.8 * rx * np.cos(ang), cy + 0.8 * ry * np.sin(ang)
        L = length * max(rx, ry)
        xm, ym = x0 + 0.5 * L * np.cos(ang), y0 + 0.5 * L * np.sin(ang) - 2
        x1, y1 = x0 + L * np.cos(ang + 0.3 * side), y0 + L * np.sin(ang + 0.3 * side)
        if banded:
            pts = [(x0, y0), (xm, ym), (x1, y1)]
            for (a, b), c in zip(zip(pts[:-1], pts[1:]), [colour, (230, 210, 170)]):
                d.line([a, b], fill=c, width=1)
            d.line([(xm, ym), ((xm + x1) / 2, (ym + y1) / 2)], fill=(235, 215, 175), width=1)
        else:
            d.line([(x0, y0), (xm, ym), (x1, y1)], fill=colour, width=1)


def _tick(rng, species, scale):
    s = SIZE * 2; im = Image.new("RGBA", (s, s), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    cx, cy = s / 2, s / 2 + 4
    rx, ry = {0: (9, 12), 1: (12, 16), 2: (13, 17), 3: (17, 20)}[species]
    rx, ry = rx * scale, ry * scale
    body = {0: (110, 40, 30), 1: (120, 70, 45), 2: (125, 80, 50), 3: (170, 160, 145)}[species]
    leg_c = {0: (40, 25, 20), 1: (80, 50, 35), 2: (85, 55, 35), 3: (60, 40, 30)}[species]
    _legs(d, cx, cy, rx, ry, rng, leg_c, banded=(species == 2), length=1.1 if species == 3 else 1.5)
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=body)
    # scutum (dorsal shield) near the head
    sr = {0: 0.75, 1: 0.8, 2: 0.7, 3: 0.35}[species]
    scol = {0: (25, 20, 18), 1: (95, 70, 55), 2: (100, 65, 40), 3: (40, 30, 25)}[species]
    d.ellipse([cx - sr * rx, cy - ry, cx + sr * rx, cy - ry + 1.2 * sr * ry], fill=scol)
    if species == 1:  # ornate enamel marbling
        for _ in range(9):
            x = cx + rng.uniform(-0.6, 0.6) * rx; y = cy - ry + rng.uniform(0.2, 1.0) * sr * ry
            r = rng.uniform(1, 2.5) * scale
            d.ellipse([x - r, y - r, x + r, y + r], fill=(220, 215, 200))
    # mouthparts (capitulum)
    ml = {0: 7, 1: 3.5, 2: 5, 3: 6}[species] * scale
    d.rectangle([cx - 1.5 * scale, cy - ry - ml, cx + 1.5 * scale, cy - ry], fill=leg_c)
    return im


def _decoy(rng, scale):
    s = SIZE * 2; im = Image.new("RGBA", (s, s), (0, 0, 0, 0)); d = ImageDraw.Draw(im); cx = cy = s / 2
    k = rng.integers(0, 4)
    if k == 0:  # seed
        d.ellipse([cx - 9 * scale, cy - 14 * scale, cx + 9 * scale, cy + 14 * scale], fill=(120, 85, 45))
        d.line([(cx, cy - 13 * scale), (cx, cy + 13 * scale)], fill=(90, 60, 30), width=1)
    elif k == 1:  # lint / fibre ball
        for _ in range(40):
            a = rng.uniform(0, 2 * np.pi); r = rng.uniform(4, 16) * scale
            d.line([(cx, cy), (cx + r * np.cos(a), cy + r * np.sin(a))], fill=(60, 60, 70), width=1)
    elif k == 2:  # crumb
        pts = [(cx + rng.uniform(-12, 12) * scale, cy + rng.uniform(-12, 12) * scale) for _ in range(7)]
        d.polygon(pts, fill=(170, 120, 70))
    else:  # spider: 8 long legs, two body parts, no scutum, no mouthparts
        _legs(d, cx, cy + 4, 6 * scale, 6 * scale, rng, (30, 30, 30), length=3.0)
        d.ellipse([cx - 7 * scale, cy - 2 * scale, cx + 7 * scale, cy + 12 * scale], fill=(50, 45, 40))
        d.ellipse([cx - 4 * scale, cy - 9 * scale, cx + 4 * scale, cy - 1 * scale], fill=(45, 40, 35))
    return im


def photo(rng, label, quality="good"):
    """label: species index 0-3, or -1 for a non-tick decoy. quality: 'good' or 'poor'."""
    scale = rng.uniform(0.75, 1.15)
    obj = _tick(rng, label, scale) if label >= 0 else _decoy(rng, scale)
    obj = obj.rotate(rng.uniform(0, 360), resample=Image.BILINEAR)
    bg = _bg(rng, SIZE * 2).convert("RGBA")
    off = rng.integers(-12, 13, 2)
    bg.alpha_composite(obj, (int(off[0]), int(off[1])))
    im = bg.convert("RGB")
    gain = rng.uniform(0.85, 1.15)
    if quality == "poor":
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(1.6, 2.8)))
        gain = rng.uniform(0.45, 0.75)
        if rng.random() < 0.5:   # partial occlusion by a finger / leaf edge
            d = ImageDraw.Draw(im); x = rng.integers(int(SIZE * 1.3), int(SIZE * 1.7)); d.rectangle([x, 0, SIZE * 2, SIZE * 2], fill=(200, 150, 125))
    arr = np.asarray(im, np.float32) * gain + rng.normal(0, 4 if quality == "good" else 14, (SIZE * 2, SIZE * 2, 3))
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize((SIZE, SIZE), Image.BILINEAR)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=int(rng.integers(35, 90))); im = Image.open(buf).convert("RGB")
    return np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0


def dataset(n, seed, p_poor=0.0, p_decoy=0.0, species_probs=(0.55, 0.25, 0.08, 0.12)):
    rng = np.random.default_rng(seed)
    X = np.empty((n, 3, SIZE, SIZE), np.float32); y = np.empty(n, int); q = np.empty(n, int)
    for i in range(n):
        lab = -1 if rng.random() < p_decoy else int(rng.choice(4, p=species_probs))
        poor = rng.random() < p_poor
        X[i] = photo(rng, lab, "poor" if poor else "good"); y[i] = lab; q[i] = int(poor)
    return X, y, q
