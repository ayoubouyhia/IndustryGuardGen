"""Génération des défauts DDPM + métriques du générateur.

1. Pool d'entraînement du segmenteur : patchs sains du TRAIN + masques procéduraux -> défauts DDPM.
2. Métriques sur patchs de VALIDATION (images jamais vues par le générateur) :
   - erreur hors masque (MAE, échelle [0,1]) sur la sortie brute du générateur ;
   - intensité du défaut dans le masque (MAE entre entrée saine et sortie, dans m) ;
   - diversité : 8 tirages pour un même couple (x, m) -> distance moyenne par paires dans m
     (L1) et LPIPS si disponible ; comparée à 8 tirages de l'opérateur procédural ;
   - quasi-doublons : distance au plus proche voisin (dans m) entre sorties DDPM et une banque
     de défauts procéduraux du train ; seuil = 1er centile des distances procédural/procédural
     (validation).
Usage : python src/gen.py --variant C --n_pool 768
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

import common as C
from ddpm import Diffusion, UNet


def load_model(variant, dev):
    ck = torch.load(os.path.join(C.OUT, "ddpm", variant, "ckpt.pt"), map_location="cpu")
    m = UNet(base=ck["args"]["base"])
    m.load_state_dict(ck["ema"])
    return m.to(dev).eval()


def sample(model, diff, xs, ms, dev, steps, eta, seed, bs=128):
    g = torch.Generator().manual_seed(seed)
    outs = []
    for i in range(0, len(xs), bs):
        x = torch.from_numpy(np.stack([C.to_tensor_img(v) for v in xs[i:i + bs]])).to(dev)
        m = torch.from_numpy(np.stack(ms[i:i + bs])[:, None]).float().to(dev)
        y = diff.ddim_sample(model, torch.cat([x, m], 1), steps=steps, eta=eta, gen=g)
        outs.append(((y.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(outs)


def pairs(X, n, rng, family=None):
    xs, ms, fam = [], [], []
    for _ in range(n):
        xs.append(np.ascontiguousarray(C.random_patch(X, rng)))
        m, f = C.random_mask(rng, family)
        ms.append(m)
        fam.append(f)
    return xs, ms, fam


def pairwise_in_mask(S, m):
    """S : k x H x W x 3 ; distance L1 moyenne par paires restreinte au masque."""
    k = len(S)
    d = []
    for i in range(k):
        for j in range(i + 1, k):
            d.append((np.abs(S[i] - S[j]).mean(-1) * m).sum() / m.sum())
    return float(np.mean(d))


def nn_rmse(A, B):
    """Distance RMSE au plus proche voisin (calcul matriciel)."""
    A, B = A.astype(np.float64), B.astype(np.float64)
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
    return np.sqrt(np.clip(d2, 0, None).min(1) / A.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="C")
    ap.add_argument("--n_pool", type=int, default=768)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--lpips", action="store_true", help="LPIPS (AlexNet ImageNet, évaluation uniquement)")
    a = ap.parse_args()
    dev = C.device()
    model = load_model(a.variant, dev)
    diff = Diffusion(dev=dev)
    out = os.path.join(C.OUT, "gen", a.variant)
    os.makedirs(out, exist_ok=True)
    lp = None
    if a.lpips:
        import lpips
        lp = lpips.LPIPS(net="alex", verbose=False).to(dev)
    metrics = {"variant": a.variant, "steps": a.steps, "eta": a.eta}
    t0 = time.time()
    for cat in C.CATS:
        # ---- pool d'entraînement (train uniquement)
        rng = random.Random(10 + C.CATS.index(cat))
        Xtr = C.load_cache(cat, "train")
        xs, ms, fam = pairs(Xtr, a.n_pool, rng)
        ts = time.time()
        Y = sample(model, diff, xs, ms, dev, a.steps, a.eta, seed=1)
        sec_per_img = (time.time() - ts) / len(Y)
        np.savez_compressed(os.path.join(out, f"{cat}_train_pool.npz"),
                            x=np.stack(xs), m=np.stack(ms).astype(np.uint8),
                            y=(Y * 255).round().astype(np.uint8), family=np.array(fam))
        # ---- métriques sur validation
        rng = random.Random(77 + C.CATS.index(cat))
        Xv = C.load_cache(cat, "val")
        mc = {"sec_per_image": sec_per_img}
        for family in ["lines", "blobs"]:
            xs, ms, _ = pairs(Xv, 128, rng, family)
            Yv = sample(model, diff, xs, ms, dev, a.steps, a.eta, seed=2)
            X0 = np.stack(xs).astype(np.float32) / 255.0
            M = np.stack(ms)[..., None]
            out_err = (np.abs(Yv - X0) * (1 - M)).sum((1, 2, 3)) / ((1 - M).sum((1, 2, 3)) * 3)
            in_int = (np.abs(Yv - X0) * M).sum((1, 2, 3)) / (M.sum((1, 2, 3)) * 3)
            Pv = np.stack([C.procedural_defect(x, m, rng) for x, m in zip(xs, ms)])
            proc_int = (np.abs(Pv - X0) * M).sum((1, 2, 3)) / (M.sum((1, 2, 3)) * 3)
            # diversité : 16 couples x 8 tirages
            div_ddpm, div_proc, lp_ddpm, lp_proc = [], [], [], []
            for j in range(16):
                rep_x, rep_m = [xs[j]] * 8, [ms[j]] * 8
                S = sample(model, diff, rep_x, rep_m, dev, a.steps, a.eta, seed=100 + j)
                Sp = np.stack([C.procedural_defect(xs[j], ms[j], rng) for _ in range(8)])
                div_ddpm.append(pairwise_in_mask(S, ms[j]))
                div_proc.append(pairwise_in_mask(Sp, ms[j]))
                if lp is not None:
                    for arr, acc in ((S, lp_ddpm), (Sp, lp_proc)):
                        t = torch.from_numpy(arr.transpose(0, 3, 1, 2) * 2 - 1).float().to(dev)
                        ii, jj = np.triu_indices(8, 1)
                        with torch.no_grad():
                            acc.append(float(lp(t[ii], t[jj]).mean()))
            # quasi-doublons vs banque procédurale du train (dans le masque)
            bank_rng = random.Random(5)
            bx, bm, _ = pairs(Xtr, 1024, bank_rng, family)
            bank = np.stack([C.procedural_defect(x, m, bank_rng) for x, m in zip(bx, bm)])
            Bf = bank.reshape(len(bank), -1)
            Gf = Yv.reshape(len(Yv), -1)
            Pf = Pv.reshape(len(Pv), -1)
            nn_g, nn_p = nn_rmse(Gf, Bf), nn_rmse(Pf, Bf)
            thr = float(np.percentile(nn_p, 1))
            mc[family] = {
                "out_mask_mae": float(out_err.mean()), "out_mask_mae_std": float(out_err.std()),
                "in_mask_intensity": float(in_int.mean()), "proc_in_mask_intensity": float(proc_int.mean()),
                "div_l1_ddpm": float(np.mean(div_ddpm)), "div_l1_proc": float(np.mean(div_proc)),
                "lpips_ddpm": float(np.mean(lp_ddpm)) if lp_ddpm else None,
                "lpips_proc": float(np.mean(lp_proc)) if lp_proc else None,
                "nn_dist_ddpm": float(nn_g.mean()), "nn_dist_proc": float(nn_p.mean()),
                "near_dup_threshold": thr, "near_dup_rate": float((nn_g < thr).mean()),
            }
            if family == "blobs":
                np.savez_compressed(os.path.join(out, f"{cat}_val_examples.npz"), x=X0[:16], m=np.stack(ms[:16]),
                                    y=Yv[:16], p=Pv[:16], div=S)
        metrics[cat] = mc
        print(cat, json.dumps(mc), flush=True)
    metrics["seconds"] = time.time() - t0
    with open(os.path.join(out, "gen_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)


if __name__ == "__main__":
    main()
