"""Segmenteur binaire léger (U-Net) pour mesurer l'utilité des défauts générés.

Conditions (même architecture, même budget, mêmes images saines de train) :
  proc       : images saines + défauts procéduraux
  proc_aug   : proc + augmentations classiques (flips, rot90, jitter photométrique, bruit)
  proc_ddpm  : proc + défauts DDPM (fraction --ratio des exemples défectueux)
  proc_aug_ddpm : proc_aug + défauts DDPM
Évaluation : uniquement sur le test officiel MVTec (vrais défauts), images 256 px, inférence
entièrement convolutive. Seuil de binarisation fixé sur la validation (images saines de
validation + défauts procéduraux), jamais sur le test.

Usage : python src/segment.py --cat grid --cond proc_ddpm --gen C --ratio 0.5 --seed 0
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import common as C


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                               nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.f(x)


class SegNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.e1, self.e2, self.e3 = Block(3, base), Block(base, 2 * base), Block(2 * base, 4 * base)
        self.b = Block(4 * base, 8 * base)
        self.d3, self.d2, self.d1 = Block(12 * base, 4 * base), Block(6 * base, 2 * base), Block(3 * base, base)
        self.o = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.b(F.max_pool2d(e3, 2))
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([up(b), e3], 1))
        d2 = self.d2(torch.cat([up(d3), e2], 1))
        d1 = self.d1(torch.cat([up(d2), e1], 1))
        return self.o(d1)


def classic_aug(x, m, rng):
    """x float [0,1] HWC, m HW. Augmentations géométriques conjointes + photométriques."""
    k = rng.randrange(4)
    x, m = np.rot90(x, k), np.rot90(m, k)
    if rng.random() < 0.5:
        x, m = x[:, ::-1], m[:, ::-1]
    x = x * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1)
    if rng.random() < 0.5:
        x = x + np.random.default_rng(rng.randrange(1 << 30)).normal(0, 0.02, x.shape)
    return np.clip(x, 0, 1).astype(np.float32), np.ascontiguousarray(m)


def load_pool(gen, cat):
    d = np.load(os.path.join(C.OUT, "gen", gen, f"{cat}_train_pool.npz"))
    return d["y"], d["m"]


def make_batch(X, pool, cond, ratio, rng, bs, p_def=0.5):
    xs, ms = [], []
    for _ in range(bs):
        if rng.random() < p_def:
            if pool is not None and rng.random() < ratio:
                j = rng.randrange(len(pool[0]))
                x = pool[0][j].astype(np.float32) / 255.0
                m = pool[1][j].astype(np.float32)
            else:
                p = C.random_patch(X, rng)
                m, _ = C.random_mask(rng)
                x = C.procedural_defect(p, m, rng)
        else:
            x = C.random_patch(X, rng).astype(np.float32) / 255.0
            m = np.zeros((C.PATCH, C.PATCH), np.float32)
        if "aug" in cond:
            x, m = classic_aug(x, m, rng)
        xs.append(np.ascontiguousarray(x).transpose(2, 0, 1) * 2 - 1)
        ms.append(np.ascontiguousarray(m)[None])
    return torch.from_numpy(np.stack(xs)).float(), torch.from_numpy(np.stack(ms)).float()


def make_val_set(cat, n_per=3, seed=123):
    """Validation fixe : images saines de validation 256 px + 0 à 2 défauts procéduraux par image."""
    rng = random.Random(seed)
    X = C.load_cache(cat, "val")
    xs, ms = [], []
    for img in X:
        for r in range(n_per):
            x = img.astype(np.float32) / 255.0
            M = np.zeros((C.RES, C.RES), np.float32)
            for _ in range(r):  # 0, 1 ou 2 défauts
                y0, x0 = rng.randrange(C.RES - C.PATCH), rng.randrange(C.RES - C.PATCH)
                p = (x[y0:y0 + C.PATCH, x0:x0 + C.PATCH] * 255).astype(np.uint8)
                m, _ = C.random_mask(rng)
                x[y0:y0 + C.PATCH, x0:x0 + C.PATCH] = C.procedural_defect(p, m, rng)
                M[y0:y0 + C.PATCH, x0:x0 + C.PATCH] = np.maximum(M[y0:y0 + C.PATCH, x0:x0 + C.PATCH], m)
            xs.append(x)
            ms.append(M)
    return np.stack(xs), np.stack(ms)


@torch.no_grad()
def predict(model, X, dev, bs=16):
    """X float [0,1] NHWC ou uint8 -> cartes de probabilité N x 256 x 256."""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs]
        x = x.astype(np.float32) / 255.0 if x.dtype == np.uint8 else x
        t = torch.from_numpy(x.transpose(0, 3, 1, 2) * 2 - 1).float().to(dev)
        out.append(torch.sigmoid(model(t)).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return inter / union if union else 1.0


def image_scores(P):
    """Score image = moyenne des 1 % de pixels les plus probables."""
    flat = P.reshape(len(P), -1)
    k = max(1, flat.shape[1] // 100)
    return np.sort(flat, 1)[:, -k:].mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", default="grid")
    ap.add_argument("--cond", default="proc", choices=["proc", "proc_aug", "proc_ddpm", "proc_aug_ddpm"])
    ap.add_argument("--gen", default="C")
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    C.seed_all(a.seed)
    dev = C.device()
    rng = random.Random(1000 + a.seed)
    X = C.load_cache(a.cat, "train")
    pool = load_pool(a.gen, a.cat) if "ddpm" in a.cond else None
    model = SegNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
    t0 = time.time()
    model.train()
    for it in range(a.iters):
        x, m = (v.to(dev) for v in make_batch(X, pool, a.cond, a.ratio, rng, a.bs))
        lo = model(x)
        p = torch.sigmoid(lo)
        dice = 1 - (2 * (p * m).sum() + 1) / (p.sum() + m.sum() + 1)
        loss = F.binary_cross_entropy_with_logits(lo, m) + dice
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    train_sec = time.time() - t0
    # seuil sur validation (procédurale)
    Xv, Mv = make_val_set(a.cat)
    Pv = predict(model, Xv, dev)
    ths = np.linspace(0.05, 0.95, 19)
    vi = [iou(Pv > t, Mv > 0.5) for t in ths]
    th = float(ths[int(np.argmax(vi))])
    # test réel
    Xt, Mt, lab = C.load_cache(a.cat, "test")
    Pt = predict(model, Xt, dev)
    lab = np.array(lab)
    defect = lab != "good"
    res = {
        "args": vars(a), "train_sec": train_sec, "threshold": th, "val_iou": float(max(vi)),
        "pixel_auroc": float(roc_auc_score(Mt.reshape(-1), Pt.reshape(-1))),
        "image_auroc": float(roc_auc_score(defect.astype(int), image_scores(Pt))),
        "iou": float(iou(Pt[defect] > th, Mt[defect] > 0)),
        "per_type": {},
    }
    for d in sorted(set(lab[defect])):
        s = lab == d
        sel = s | (lab == "good")
        res["per_type"][d] = {
            "n": int(s.sum()),
            "iou": float(iou(Pt[s] > th, Mt[s] > 0)),
            "pixel_auroc": float(roc_auc_score(Mt[sel].reshape(-1), Pt[sel].reshape(-1))),
        }
    tag = a.tag or f"{a.cond}" + (f"_{a.gen}_r{a.ratio}" if "ddpm" in a.cond else "")
    out = os.path.join(C.OUT, "seg", a.cat, tag)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"seed{a.seed}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    np.save(os.path.join(out, f"seed{a.seed}_maps.npy"), Pt.astype(np.float16))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_type", "args")} | {"tag": tag, "cat": a.cat}))


if __name__ == "__main__":
    main()
