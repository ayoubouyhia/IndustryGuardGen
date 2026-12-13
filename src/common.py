"""Utilitaires communs : chargement des données, partitions, masques et défauts procéduraux.

Toutes les images sont redimensionnées à RES x RES (Lanczos) et converties en RGB.
Le générateur et le segmenteur travaillent sur des patchs PATCH x PATCH.
"""
import json
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
MVTEC = os.path.join(DATA, "mvtec")
CACHE = os.path.join(DATA, "cache")
OUT = os.path.join(ROOT, "outputs")
CATS = ["grid", "tile"]
RES = 256
PATCH = 64


def device():
    import torch
    if os.environ.get("FORCE_CPU"):
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(s):
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


# ---------------------------------------------------------------- partitions
def make_splits(val_frac=0.15, seed=0):
    """Train/val tirés du train sain officiel (par image) ; test officiel réservé à l'évaluation."""
    rng = random.Random(seed)
    splits = {}
    for c in CATS:
        good = sorted(os.listdir(os.path.join(MVTEC, "train", c, "good")))
        good = [f"train/{c}/good/{f}" for f in good if f.endswith(".png")]
        rng.shuffle(good)
        nv = int(round(val_frac * len(good)))
        test = []
        for d in sorted(os.listdir(os.path.join(MVTEC, "test", c))):
            for f in sorted(os.listdir(os.path.join(MVTEC, "test", c, d))):
                if f.endswith(".png") and not f.endswith("_mask.png"):
                    test.append(f"test/{c}/{d}/{f}")
        splits[c] = {"train": sorted(good[nv:]), "val": sorted(good[:nv]), "test": test}
                # Contrôle des fuites : les trois partitions doivent être disjointes
        tr, va, te = set(splits[c]["train"]), set(splits[c]["val"]), set(splits[c]["test"])
        assert not (tr & va) and not (tr & te) and not (va & te), f"fuite entre partitions ({c})"
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "splits.json"), "w") as fh:
        json.dump(splits, fh, indent=1)
    return splits


def load_splits():
    with open(os.path.join(DATA, "splits.json")) as fh:
        return json.load(fh)


def _load_img(rel):
    im = Image.open(os.path.join(MVTEC, rel)).convert("RGB").resize((RES, RES), Image.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def _load_mask(rel):
    parts = rel.split("/")
    if parts[2] == "good":
        return np.zeros((RES, RES), np.uint8)
    mp = os.path.join(MVTEC, rel.replace(".png", "_mask.png"))
    m = Image.open(mp).convert("L").resize((RES, RES), Image.NEAREST)
    return (np.asarray(m) > 127).astype(np.uint8)


def build_cache():
    """Met en cache les images 256 px (uint8) par catégorie et partition."""
    os.makedirs(CACHE, exist_ok=True)
    sp = load_splits()
    for c in CATS:
        for part in ["train", "val", "test"]:
            files = sp[c][part]
            X = np.stack([_load_img(f) for f in files])
            np.save(os.path.join(CACHE, f"{c}_{part}_x.npy"), X)
            if part == "test":
                M = np.stack([_load_mask(f) for f in files])
                np.save(os.path.join(CACHE, f"{c}_{part}_m.npy"), M)
                lab = [f.split("/")[2] for f in files]
                with open(os.path.join(CACHE, f"{c}_{part}_labels.json"), "w") as fh:
                    json.dump(lab, fh)


def load_cache(c, part):
    X = np.load(os.path.join(CACHE, f"{c}_{part}_x.npy"))
    if part == "test":
        M = np.load(os.path.join(CACHE, f"{c}_{part}_m.npy"))
        with open(os.path.join(CACHE, f"{c}_{part}_labels.json")) as fh:
            lab = json.load(fh)
        return X, M, lab
    return X


def random_patch(X, rng, size=PATCH):
    i = rng.randrange(len(X))
    y0 = rng.randrange(RES - size + 1)
    x0 = rng.randrange(RES - size + 1)
    return X[i, y0:y0 + size, x0:x0 + size]


# ------------------------------------------------------- masques procéduraux
def mask_lines(rng, size=PATCH):
    """Famille 'traits fins' : 1 à 3 segments/courbes, épaisseur 1 à 3 px."""
    im = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(im)
    for _ in range(rng.randint(1, 3)):
        pts = []
        x, y = rng.uniform(8, size - 8), rng.uniform(8, size - 8)
        ang = rng.uniform(0, 2 * np.pi)
        L = rng.uniform(12, 40)
        n = rng.randint(2, 4)
        for _ in range(n + 1):
            pts.append((x, y))
            ang += rng.uniform(-0.6, 0.6)
            x += np.cos(ang) * L / n
            y += np.sin(ang) * L / n
        d.line(pts, fill=255, width=rng.randint(1, 3))
    return (np.asarray(im) > 0).astype(np.float32)


def mask_blobs(rng, size=PATCH):
    """Famille 'taches' : 1 à 3 polygones irréguliers de rayon 4 à 13 px."""
    im = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(im)
    for _ in range(rng.randint(1, 3)):
        cx, cy = rng.uniform(12, size - 12), rng.uniform(12, size - 12)
        r = rng.uniform(4, 13)
        k = rng.randint(7, 12)
        pts = []
        for j in range(k):
            a = 2 * np.pi * j / k
            rr = r * rng.uniform(0.6, 1.3)
            pts.append((cx + rr * np.cos(a), cy + rr * np.sin(a)))
        d.polygon(pts, fill=255)
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    return (np.asarray(im) > 110).astype(np.float32)


def random_mask(rng, family=None):
    family = family or rng.choice(["lines", "blobs"])
    m = mask_lines(rng) if family == "lines" else mask_blobs(rng)
    if m.sum() < 4:
        return random_mask(rng, family)
    return m, family


# ------------------------------------------------------ défauts procéduraux
def procedural_defect(x, m, rng):
    """Opérateur procédural documenté. x : patch uint8 HxWx3 ; m : masque binaire HxW.
    Modifie uniquement les pixels de m (alpha = flou gaussien de m, recoupé par m).
    Effets tirés au hasard : assombrissement / éclaircissement / teinte, bruit
    texturé, lissage (perte de texture). Renvoie un patch float32 dans [0, 1]."""
    xf = x.astype(np.float32) / 255.0
    H, W = m.shape
    alpha = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0))), np.float32) / 255.0
    alpha = np.clip(alpha * 1.6, 0, 1) * m  # strictement contenu dans m
    alpha *= rng.uniform(0.6, 1.0)
    kind = rng.choice(["dark", "bright", "tint"])
    if kind == "dark":
        col = np.full(3, rng.uniform(0.0, 0.25), np.float32)
    elif kind == "bright":
        col = np.full(3, rng.uniform(0.75, 1.0), np.float32)
    else:
        col = np.array([rng.uniform(0, 1) for _ in range(3)], np.float32)
    target = np.broadcast_to(col, xf.shape).copy()
    # texture interne : bruit lissé
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0.02, 0.12), (H, W, 1))
    noise = np.asarray(Image.fromarray(((noise[..., 0] + 0.5) * 255).clip(0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(0.7)), np.float32)[..., None] / 255.0 - 0.5
    target = target + noise
    if rng.random() < 0.4:  # lissage de la texture d'origine mélangé à la couleur
        blur = np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(2.0)), np.float32) / 255.0
        target = 0.5 * target + 0.5 * blur
    y = xf * (1 - alpha[..., None]) + target * alpha[..., None]
    return np.clip(y, 0, 1).astype(np.float32)


def to_tensor_img(a):
    """uint8 HWC ou float [0,1] HWC -> float32 CHW dans [-1, 1]."""
    a = np.asarray(a)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    return (a.transpose(2, 0, 1) * 2 - 1).astype(np.float32)
