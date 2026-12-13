"""Agrégation des résultats, intervalles de confiance bootstrap, tableaux LaTeX et figures."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

import common as C

FIG = os.path.join(C.ROOT, "report", "figures")
TAB = os.path.join(C.ROOT, "report", "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

COND_ORDER = [
    ("proc", "(A) Normal + procedural"),
    ("proc_aug", "(B) A + classical aug."),
    ("proc_ddpm_C_r0.5", "(C) A + DDPM-C (50\\,\\%)"),
    ("proc_aug_ddpm_C_r0.5", "(C') B + DDPM-C (50\\,\\%)"),
    ("proc_aug_ddpm_C_r0.25", "(C') B + DDPM-C (25\\,\\%)"),
    ("proc_aug_ddpm_A_r0.5", "B + DDPM-A (50\\,\\%)"),
]


def seg_results():
    rows = {}
    for cat in C.CATS:
        for tag, _ in COND_ORDER:
            fs = sorted(glob.glob(os.path.join(C.OUT, "seg", cat, tag, "seed*.json")))
            if fs:
                rows[(cat, tag)] = [json.load(open(f)) for f in fs]
    return rows


def bootstrap_pixel_auroc(cat, tag, B=300, seed=0):
    maps = sorted(glob.glob(os.path.join(C.OUT, "seg", cat, tag, "seed*_maps.npy")))
    P = np.mean([np.load(f).astype(np.float32) for f in maps], 0)
    _, M, _ = C.load_cache(cat, "test")
    n = len(P)
    P = P.reshape(n, 64, 4, 64, 4).mean((2, 4))
    M = M.reshape(n, 64, 4, 64, 4).max((2, 4))
    rng = np.random.default_rng(seed)
    point = roc_auc_score(M.reshape(-1), P.reshape(-1))
    bs = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        y = M[idx].reshape(-1)
        if y.min() == y.max():
            continue
        bs.append(roc_auc_score(y, P[idx].reshape(-1)))
    return point, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(v, s=None, d=3):
    return f"{v:.{d}f}" if s is None else f"{v:.{d}f} $\\pm$ {s:.{d}f}"


def tables():
    rows = seg_results()
    summary = {}
    lines = []
    for cat in C.CATS:
        lines.append(f"\\midrule\n\\multicolumn{{5}}{{l}}{{\\textit{{{cat}}}}}\\\\")
        for tag, name in COND_ORDER:
            if (cat, tag) not in rows:
                continue
            R = rows[(cat, tag)]
            pa = np.array([r["pixel_auroc"] for r in R])
            ia = np.array([r["image_auroc"] for r in R])
            io = np.array([r["iou"] for r in R])
            pt, lo, hi = bootstrap_pixel_auroc(cat, tag)
            summary[f"{cat}/{tag}"] = dict(pixel_auroc=pa.mean(), pixel_auroc_std=pa.std(), image_auroc=ia.mean(),
                                           image_auroc_std=ia.std(), iou=io.mean(), iou_std=io.std(),
                                           ens_pixel_auroc=pt, ci=[lo, hi], n_seeds=len(R),
                                           per_type={k: float(np.mean([r["per_type"][k]["iou"] for r in R]))
                                                     for k in R[0]["per_type"]},
                                           per_type_auroc={k: float(np.mean([r["per_type"][k]["pixel_auroc"] for r in R]))
                                                           for k in R[0]["per_type"]})
            lines.append(f"{name} & {fmt(pa.mean(), pa.std())} & {pt:.3f} [{lo:.3f}, {hi:.3f}] & "
                         f"{fmt(ia.mean(), ia.std())} & {fmt(io.mean(), io.std())}\\\\")
    with open(os.path.join(TAB, "seg_main.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(C.OUT, "summary_seg.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    # tableau par type de défaut (IoU), conditions A, B, meilleure C
    lines = []
    for cat in C.CATS:
        keys = [t for t, _ in COND_ORDER if f"{cat}/{t}" in summary]
        types = list(summary[f"{cat}/{keys[0]}"]["per_type"].keys())
        for d in types:
            vals = [summary[f"{cat}/{t}"]["per_type_auroc"][d] for t in ["proc", "proc_aug", "proc_aug_ddpm_C_r0.5"]
                    if f"{cat}/{t}" in summary]
            ious = [summary[f"{cat}/{t}"]["per_type"][d] for t in ["proc", "proc_aug", "proc_aug_ddpm_C_r0.5"]
                    if f"{cat}/{t}" in summary]
            n = rows[(cat, "proc")][0]["per_type"][d]["n"]
            lines.append(f"{cat} & {d.replace('_', ' ')} & {n} & " +
                         " & ".join(f"{v:.3f}" for v in vals) + " & " + " & ".join(f"{v:.3f}" for v in ious) + "\\\\")
    with open(os.path.join(TAB, "seg_per_type.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return summary


def gen_tables():
    lines = []
    allm = {}
    for v in ["A", "B", "C"]:
        p = os.path.join(C.OUT, "gen", v, "gen_metrics.json")
        if not os.path.exists(p):
            continue
        g = json.load(open(p))
        allm[v] = g
        for cat in C.CATS:
            for fam in ["lines", "blobs"]:
                m = g[cat][fam]
                lp = f"{m['lpips_ddpm']:.3f}" if m.get("lpips_ddpm") is not None else "--"
                lines.append(f"DDPM-{v} & {cat} & {'lines' if fam == 'lines' else 'blobs'} & {m['out_mask_mae']:.4f} & "
                             f"{m['in_mask_intensity']:.3f} & {m['div_l1_ddpm']:.3f} & {lp} & "
                             f"{100 * m['near_dup_rate']:.1f}\\\\")
    # ligne de référence procédurale (identique pour toutes les variantes)
    if allm:
        g = next(iter(allm.values()))
        for cat in C.CATS:
            for fam in ["lines", "blobs"]:
                m = g[cat][fam]
                lp = f"{m['lpips_proc']:.3f}" if m.get("lpips_proc") is not None else "--"
                lines.append(f"Procedural & {cat} & {'lines' if fam == 'lines' else 'blobs'} & 0 & "
                             f"{m['proc_in_mask_intensity']:.3f} & {m['div_l1_proc']:.3f} & {lp} & --\\\\")
    with open(os.path.join(TAB, "gen_metrics.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return allm


def fig_gen():
    for cat in C.CATS:
        ex = {v: np.load(os.path.join(C.OUT, "gen", v, f"{cat}_val_examples.npz")) for v in ["A", "B", "C"]
              if os.path.exists(os.path.join(C.OUT, "gen", v, f"{cat}_val_examples.npz"))}
        if not ex:
            continue
        e0 = ex[next(iter(ex))]
        k = 6
        cols = ["Healthy $x$", "Mask $m$", "Procedural"] + [f"DDPM-{v}" for v in ex] + ["|DDPM-C $-$ x|"]
        fig, ax = plt.subplots(k, len(cols), figsize=(1.45 * len(cols), 1.45 * k))
        for i in range(k):
            ims = [e0["x"][i], e0["m"][i], e0["p"][i]] + [ex[v]["y"][i] for v in ex]
            last = ex.get("C", ex[next(iter(ex))])["y"][i]
            ims.append(np.abs(last - e0["x"][i]).mean(-1) * 3)
            for j, im in enumerate(ims):
                a = ax[i, j]
                a.imshow(np.clip(im, 0, 1), cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=1)
                a.set_xticks([]); a.set_yticks([])
                if i == 0:
                    a.set_title(cols[j], fontsize=8)
        plt.tight_layout(pad=0.2)
        plt.savefig(os.path.join(FIG, f"gen_{cat}.pdf"), dpi=200)
        plt.close()
    # diversité : 8 tirages pour le même (x, m)
    fig, ax = plt.subplots(2, 9, figsize=(13, 3.2))
    for r, cat in enumerate(C.CATS):
        p = os.path.join(C.OUT, "gen", "C", f"{cat}_val_examples.npz")
        if not os.path.exists(p):
            continue
        e = np.load(p)
        ax[r, 0].imshow(e["m"][15], cmap="gray"); ax[r, 0].set_ylabel(cat)
        for j in range(8):
            ax[r, j + 1].imshow(np.clip(e["div"][j], 0, 1))
        for a in ax[r]:
            a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_title("mask", fontsize=8)
    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(FIG, "diversity.pdf"), dpi=200)
    plt.close()


def fig_curves():
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
    for v, c in zip("ABC", ["#1f77b4", "#ff7f0e", "#2ca02c"]):
        p = os.path.join(C.OUT, "ddpm", v, "train_log.json")
        if not os.path.exists(p):
            continue
        L = json.load(open(p))["log"]
        it = [l["it"] for l in L]
        ax[0].plot(it, np.convolve([l["den"] for l in L], np.ones(5) / 5, "same"), label=f"DDPM-{v}", color=c)
        if "pres" in L[0]:
            ax[1].plot(it, np.convolve([l["pres"] for l in L], np.ones(5) / 5, "same"), label=f"DDPM-{v}", color=c)
    ax[0].set_title("Denoising loss"); ax[1].set_title("Out-of-mask preservation loss")
    for a in ax:
        a.set_xlabel("iteration"); a.legend(fontsize=8); a.set_yscale("log")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "curves.pdf"))
    plt.close()


def fig_seg():
    for cat in C.CATS:
        X, M, lab = C.load_cache(cat, "test")
        lab = np.array(lab)
        idx = [np.where(lab == d)[0][0] for d in sorted(set(lab)) if d != "good"][:5]
        tags = [("proc", "A"), ("proc_aug", "B"), ("proc_aug_ddpm_C_r0.5", "B+DDPM-C")]
        maps = {}
        for t, _ in tags:
            fs = sorted(glob.glob(os.path.join(C.OUT, "seg", cat, t, "seed*_maps.npy")))
            if fs:
                maps[t] = np.mean([np.load(f).astype(np.float32) for f in fs], 0)
        cols = 2 + len(maps)
        fig, ax = plt.subplots(len(idx), cols, figsize=(1.6 * cols, 1.6 * len(idx)))
        for i, k in enumerate(idx):
            ax[i, 0].imshow(X[k]); ax[i, 0].set_ylabel(lab[k].replace("_", " "), fontsize=7)
            ax[i, 1].imshow(M[k], cmap="gray")
            for j, (t, name) in enumerate([tg for tg in tags if tg[0] in maps]):
                ax[i, 2 + j].imshow(maps[t][k], cmap="inferno", vmin=0, vmax=1)
                if i == 0:
                    ax[i, 2 + j].set_title(name, fontsize=8)
            for a in ax[i]:
                a.set_xticks([]); a.set_yticks([])
        ax[0, 0].set_title("Real test", fontsize=8); ax[0, 1].set_title("Ground truth", fontsize=8)
        plt.tight_layout(pad=0.2)
        plt.savefig(os.path.join(FIG, f"seg_{cat}.pdf"), dpi=150)
        plt.close()


def fig_masks():
    import random
    rng = random.Random(3)
    Xtr = C.load_cache("tile", "train")
    Xg = C.load_cache("grid", "train")
    fig, ax = plt.subplots(2, 8, figsize=(11, 3))
    for j in range(8):
        fam = "lines" if j < 4 else "blobs"
        X = Xg if j % 2 == 0 else Xtr
        p = C.random_patch(X, rng)
        m, _ = C.random_mask(rng, fam)
        ax[0, j].imshow(m, cmap="gray")
        ax[1, j].imshow(C.procedural_defect(p, m, rng))
        ax[0, j].set_title("thin lines" if fam == "lines" else "blobs", fontsize=8)
        for a in ax[:, j]:
            a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(pad=0.2)
    plt.savefig(os.path.join(FIG, "masks.pdf"), dpi=200)
    plt.close()


if __name__ == "__main__":
    fig_masks()
    fig_curves()
    allm = gen_tables()
    fig_gen()
    s = tables()
    fig_seg()
    print(json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()
                          if kk in ("pixel_auroc", "image_auroc", "iou", "ci")} for k, v in s.items()}, indent=0, default=float))
