"""Contrôle de mémorisation dans un espace de caractéristiques (protocole commun).

Pour chaque variante : sorties DDPM sur patchs de VALIDATION -> plus proche voisin dans une banque
de cibles d'entraînement (patchs du TRAIN + défauts procéduraux, c.-à-d. ce que le générateur a vu),
en distance cosinus sur les caractéristiques AlexNet ImageNet (réseau d'évaluation uniquement,
le même que LPIPS, jamais utilisé dans une perte).
Seuil de quasi-doublon fixé sur validation : 1er centile des distances (cibles procédurales de
validation -> banque). Produit aussi une grille des plus proches voisins.
"""
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

import common as C


def feats(net, A, dev, bs=256):
    out = []
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]
    with torch.no_grad():
        for i in range(0, len(A), bs):
            t = torch.from_numpy(np.ascontiguousarray(A[i:i + bs].transpose(0, 3, 1, 2))).float().to(dev)
            t = F.interpolate(t, size=128, mode="bilinear", align_corners=False)
            f = net((t - mean) / std)
            out.append(F.normalize(f.flatten(1), dim=1).cpu())
    return torch.cat(out)


def main():
    dev = C.device()
    net = torchvision.models.alexnet(weights="IMAGENET1K_V1").features[:8].to(dev).eval()
    res = {}
    fig, ax = plt.subplots(4, 6, figsize=(9, 6.2))
    for ci, cat in enumerate(C.CATS):
        rng = random.Random(42 + ci)
        Xtr = C.load_cache(cat, "train")
        bank = []
        for _ in range(2048):
            p = C.random_patch(Xtr, rng)
            m, _ = C.random_mask(rng)
            bank.append(C.procedural_defect(p, m, rng))
        bank = np.stack(bank)
        Fb = feats(net, bank, dev)
        Xv = C.load_cache(cat, "val")
        vt = []
        for _ in range(256):
            p = C.random_patch(Xv, rng)
            m, _ = C.random_mask(rng)
            vt.append(C.procedural_defect(p, m, rng))
        d_val = 1 - (feats(net, np.stack(vt), dev) @ Fb.T).max(1).values.numpy()
        thr = float(np.percentile(d_val, 1))
        res[cat] = {"threshold": thr, "val_proc_nn_mean": float(d_val.mean())}
        for v in ["A", "B", "C"]:
            p = os.path.join(C.OUT, "gen", v, f"{cat}_val_examples.npz")
            pool = os.path.join(C.OUT, "gen", v, f"{cat}_train_pool.npz")
            if not os.path.exists(p):
                continue
            # sorties DDPM conditionnées sur la validation (16 exemples) + diversité (8) => 24 ;
            # on y ajoute 256 sorties du pool (conditionnées sur le train) pour un taux plus stable
            e = np.load(p)
            G = np.concatenate([e["y"], e["div"], np.load(pool)["y"][:256].astype(np.float32) / 255.0])
            sim = feats(net, G, dev) @ Fb.T
            d = 1 - sim.max(1).values.numpy()
            res[cat][v] = {"nn_mean": float(d.mean()), "nn_min": float(d.min()),
                           "near_dup_rate": float((d < thr).mean()), "n": int(len(d))}
            if v == "C":
                idx = sim.max(1).indices.numpy()
                for j in range(3):
                    r = 2 * ci + (j // 3)
                    ax[2 * ci, 2 * j].imshow(np.clip(G[j], 0, 1)); ax[2 * ci, 2 * j + 1].imshow(bank[idx[j]])
                    ax[2 * ci + 1, 2 * j].imshow(np.clip(G[24 + j], 0, 1)); ax[2 * ci + 1, 2 * j + 1].imshow(bank[idx[24 + j]])
                ax[2 * ci, 0].set_ylabel(cat)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    for j in range(3):
        ax[0, 2 * j].set_title("DDPM-C", fontsize=8); ax[0, 2 * j + 1].set_title("nearest train", fontsize=8)
    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(C.ROOT, "report", "figures", "nn_grid.pdf"), dpi=200)
    with open(os.path.join(C.OUT, "memorization.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
