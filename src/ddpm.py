"""DDPM conditionnel d'inpainting de défauts (entraîné depuis zéro).

Entrée du U-Net : [x_t (3), image saine x (3), masque m (1)] -> bruit prédit (3).
Variantes :
  A : perte standard de prédiction du bruit (référence)
  B : A + perte de préservation hors masque  L1((1-m) * (x0_hat - x)) pondérée par alpha_bar_t
  C : B + pondération de la perte de débruitage dans le masque  w = 1 + alpha_in * m

Usage : python src/ddpm.py --variant A --iters 6000
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C


# ------------------------------------------------------------------ U-Net
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, drop=0.1):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.drop = nn.Dropout(drop)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(temb)[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.o = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, Cc, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, Cc, H * W).unbind(1)
        h = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return x + self.o(h.transpose(1, 2).reshape(B, Cc, H, W))


class UNet(nn.Module):
    def __init__(self, cin=7, cout=3, base=32, mults=(1, 2, 2), attn_res=(16,), res=64):
        super().__init__()
        tdim = base * 4
        self.base = base
        self.temb = nn.Sequential(nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inc = nn.Conv2d(cin, base, 3, padding=1)
        self.down = nn.ModuleList()
        chs = [base]
        c = base
        r = res
        for i, m in enumerate(mults):
            blocks = nn.ModuleList()
            for _ in range(2):
                blocks.append(ResBlock(c, base * m, tdim))
                c = base * m
                blocks.append(Attn(c) if r in attn_res else nn.Identity())
                chs.append(c)
            ds = nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(mults) - 1 else None
            if ds is not None:
                chs.append(c)
                r //= 2
            self.down.append(nn.ModuleDict({"blocks": blocks, "ds": ds or nn.Identity()}))
        self.mid1 = ResBlock(c, c, tdim)
        self.mida = Attn(c)
        self.mid2 = ResBlock(c, c, tdim)
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            blocks = nn.ModuleList()
            for _ in range(3):
                blocks.append(ResBlock(c + chs.pop(), base * m, tdim))
                c = base * m
                blocks.append(Attn(c) if r in attn_res else nn.Identity())
            us = i > 0
            if us:
                r *= 2
            self.up.append(nn.ModuleDict({"blocks": blocks,
                                          "us": nn.Conv2d(c, c, 3, padding=1) if us else nn.Identity()}))
            self.up[-1].do_up = us
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, cout, 3, padding=1))
        self.n_down = len(mults)

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.base))
        h = self.inc(x)
        hs = [h]
        for i, d in enumerate(self.down):
            bl = d["blocks"]
            for j in range(0, len(bl), 2):
                h = bl[j + 1](bl[j](h, temb))
                hs.append(h)
            if i < self.n_down - 1:
                h = d["ds"](h)
                hs.append(h)
        h = self.mid2(self.mida(self.mid1(h, temb)), temb)
        for u in self.up:
            bl = u["blocks"]
            for j in range(0, len(bl), 2):
                h = bl[j + 1](bl[j](torch.cat([h, hs.pop()], 1), temb))
            if u.do_up:
                h = u["us"](F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.out(h)


# -------------------------------------------------------------- diffusion
class Diffusion:
    def __init__(self, T=1000, dev="cpu"):
        self.T = T
        s = 0.008
        t = torch.linspace(0, T, T + 1, dtype=torch.float64)
        ab = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
        ab = ab / ab[0]
        betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
        self.alpha_bar = torch.cumprod(1 - betas, 0).float().to(dev)

    def q_sample(self, x0, t, eps):
        ab = self.alpha_bar[t][:, None, None, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps

    @torch.no_grad()
    def ddim_sample(self, model, cond, steps=50, eta=0.0, gen=None):
        """cond : [x_sain (3), m (1)]. Échantillonnage DDIM déterministe (eta=0) ou stochastique."""
        B, _, H, W = cond.shape
        dev = cond.device
        x = torch.randn(B, 3, H, W, generator=gen, device="cpu").to(dev)
        ts = torch.linspace(self.T - 1, 0, steps).long().tolist()
        for i, t in enumerate(ts):
            tt = torch.full((B,), t, device=dev, dtype=torch.long)
            eps = model(torch.cat([x, cond], 1), tt)
            ab = self.alpha_bar[t]
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            if i == len(ts) - 1:
                x = x0
                break
            abp = self.alpha_bar[ts[i + 1]]
            sig = eta * ((1 - abp) / (1 - ab) * (1 - ab / abp)).sqrt()
            noise = torch.randn(x.shape, generator=gen, device="cpu").to(dev)
            x = abp.sqrt() * x0 + (1 - abp - sig ** 2).clamp(min=0).sqrt() * eps + sig * noise
        return x


# ------------------------------------------------------- données d'entraînement
def make_batch(Xs, rng, bs):
    """Paires (sain, masque, cible procédurale) tirées à la volée sur le train sain des 2 catégories."""
    xs, ms, ys = [], [], []
    for _ in range(bs):
        X = Xs[rng.randrange(len(Xs))]
        p = C.random_patch(X, rng)
        if rng.random() < 0.5:
            p = p[:, ::-1]
        if rng.random() < 0.5:
            p = p[::-1]
        p = np.ascontiguousarray(p)
        m, _ = C.random_mask(rng)
        y = C.procedural_defect(p, m, rng)
        xs.append(C.to_tensor_img(p))
        ms.append(m[None])
        ys.append(C.to_tensor_img(y))
    return (torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ms)).float(),
            torch.from_numpy(np.stack(ys)))


def loss_fn(model, diff, x, m, y, variant, lam_pres=1.0, alpha_in=4.0):
    B = x.shape[0]
    t = torch.randint(0, diff.T, (B,), device=x.device)
    eps = torch.randn_like(y)
    yt = diff.q_sample(y, t, eps)
    pred = model(torch.cat([yt, x, m], 1), t)
    se = (pred - eps) ** 2
    if variant == "C":
        w = 1 + alpha_in * m
        l_den = (se * w).sum() / (w.sum() * 3)
    else:
        l_den = se.mean()
    logs = {"den": l_den.item()}
    loss = l_den
    if variant in ("B", "C"):
        ab = diff.alpha_bar[t][:, None, None, None]
        x0 = (yt - (1 - ab).sqrt() * pred) / ab.sqrt()
        out = 1 - m
        l_pres = (ab * out * (x0.clamp(-1, 1) - x).abs()).sum() / (out.sum() * 3 + 1e-6)
        loss = loss + lam_pres * l_pres
        logs["pres"] = l_pres.item()
    return loss, logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A", choices=["A", "B", "C"])
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", type=int, default=32)
    a = ap.parse_args()
    C.seed_all(a.seed)
    dev = C.device()
    Xs = [C.load_cache(c, "train") for c in C.CATS]
    rng = random.Random(a.seed)
    model = UNet(base=a.base).to(dev)
    ema = UNet(base=a.base).to(dev)
    ema.load_state_dict(model.state_dict())
    ema.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    diff = Diffusion(dev=dev)
    out = os.path.join(C.OUT, "ddpm", a.variant)
    os.makedirs(out, exist_ok=True)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"variant {a.variant} params {nparams/1e6:.2f}M device {dev}", flush=True)
    log = []
    t0 = time.time()
    for it in range(1, a.iters + 1):
        x, m, y = (v.to(dev) for v in make_batch(Xs, rng, a.bs))
        lr = a.lr * min(1.0, it / 300)
        for g in opt.param_groups:
            g["lr"] = lr
        loss, logs = loss_fn(model, diff, x, m, y, a.variant)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            d = min(0.999, (1 + it) / (10 + it))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        if it % 100 == 0:
            logs.update(it=it, loss=loss.item(), sec=round(time.time() - t0, 1))
            log.append(logs)
            print(json.dumps(logs), flush=True)
        if it % 1000 == 0 or it == a.iters:
            torch.save({"ema": ema.state_dict(), "args": vars(a), "it": it}, os.path.join(out, "ckpt.pt"))
    with open(os.path.join(out, "train_log.json"), "w") as fh:
        json.dump({"args": vars(a), "params": nparams, "seconds": time.time() - t0, "log": log}, fh, indent=1)


if __name__ == "__main__":
    main()
