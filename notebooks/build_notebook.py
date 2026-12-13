"""Construit et exécute notebooks/IndustryGuardGen_resultats.ipynb (résultats du projet).

Usage (depuis la racine du dépôt) : .venv/bin/python notebooks/build_notebook.py
Le notebook ne réentraîne rien (voir run_all.sh, ~3,7 h de GPU) : il recharge les poids
et les résultats produits par les scripts, et relance une génération DDPM en direct.
"""
import os

import nbformat as nbf
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# IndustryGuard Gen — notebook de résultats

**Génération localisée de défauts industriels par diffusion conditionnelle d'inpainting**
Projet du module *IA générative visuelle* (fiche 03), EMSI, décembre 2026.
Groupe : Ayoub Ouyhia, Anas Laouiej, Aya El Haddad, Habib Bousellam, Safaa Nour.

Ce notebook présente l'ensemble des résultats de l'article :

1. Données et partitions (MVTec AD, `grid` et `tile`)
2. Défauts procéduraux (supervision, variante P)
3. Générateur DDPM conditionnel : courbes d'entraînement et **génération en direct**
4. Ablation A / B / C : localité, intensité, diversité
5. Dataset généré (pools DDPM utilisés pour le segmenteur)
6. Contrôle de mémorisation
7. Utilité en aval : segmentation des vrais défauts (AUROC, IC 95 %, par type)

Les entraînements (3 générateurs, 36 segmenteurs, ~3,7 h de GPU sur Apple M2) sont lancés par `run_all.sh` ;
ce notebook recharge leurs poids et leurs sorties (`outputs/`)."""),
code("""import os, sys, json, random
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
ROOT = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'src')); os.chdir(ROOT)
import common as C
from ddpm import Diffusion
from gen import load_model, sample
pd.set_option('display.precision', 3)
dev = C.device()
print('PyTorch', torch.__version__, '| device :', dev)"""),
md("## 1. Données et partitions\nPartitions figées **avant toute génération**, coupe par image (graine 0), test officiel réservé à l'évaluation. Une assertion dans `make_splits` vérifie qu'aucune image n'est partagée."),
code("""S = C.load_splits()
rows = []
for c in C.CATS:
    te = S[c]['test']
    rows.append({'catégorie': c, 'train': len(S[c]['train']), 'validation': len(S[c]['val']),
                 'test sain': sum('/good/' in f for f in te), 'test défaut': sum('/good/' not in f for f in te)})
    tr, va, tt = set(S[c]['train']), set(S[c]['val']), set(te)
    assert not (tr & va) and not (tr & tt) and not (va & tt)
print('Partitions disjointes : OK')
pd.DataFrame(rows).set_index('catégorie')"""),
code("""fig, ax = plt.subplots(2, 4, figsize=(14, 7))
for i, c in enumerate(C.CATS):
    Xtr = C.load_cache(c, 'train'); Xt, Mt, lab = C.load_cache(c, 'test')
    ax[i, 0].imshow(Xtr[0]); ax[i, 0].set_title(f'{c} — train (sain)')
    j = [k for k, l in enumerate(lab) if l != 'good'][0]
    ax[i, 1].imshow(Xt[j]); ax[i, 1].set_title(f'test — {lab[j]}')
    ax[i, 2].imshow(Mt[j], cmap='gray'); ax[i, 2].set_title('vérité terrain')
    j2 = [k for k, l in enumerate(lab) if l not in ('good', lab[j])][0]
    ax[i, 3].imshow(Xt[j2]); ax[i, 3].set_title(f'test — {lab[j2]}')
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.show()"""),
md("## 2. Défauts procéduraux\nMasques en **traits fins** ou en **taches** ; l'opérateur ne modifie que les pixels du masque."),
code("""rng = random.Random(0)
fig, ax = plt.subplots(3, 6, figsize=(14, 7))
for j in range(6):
    c = C.CATS[j % 2]; X = C.load_cache(c, 'train')
    p = C.random_patch(X, rng); m, fam = C.random_mask(rng, 'lines' if j < 3 else 'blobs')
    d = C.procedural_defect(p, m, rng)
    ax[0, j].imshow(p); ax[0, j].set_title(f'{c} sain')
    ax[1, j].imshow(m, cmap='gray'); ax[1, j].set_title(f'masque ({fam})')
    ax[2, j].imshow(d); ax[2, j].set_title('défaut procédural')
    out = np.abs(d - p.astype(np.float32) / 255).max(-1)[m == 0].max()
    assert out < 1e-6, 'modification hors masque'
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.show()
print('Aucun pixel modifié hors masque : OK')"""),
md("## 3. Générateur DDPM conditionnel\nU-Net (1,63 M paramètres, entraîné depuis zéro), entrée `[y_t, x, m]` (7 canaux), calendrier cosinus T = 1000, EMA 0,999, 2000 itérations × 32. Trois variantes : **A** (référence), **B** (+ préservation hors masque), **C** (B + pondération dans le masque)."),
code("""rows, fig, ax = [], *plt.subplots(1, 2, figsize=(13, 4))
for v in 'ABC':
    L = json.load(open(f'outputs/ddpm/{v}/train_log.json'))
    it = [r['it'] for r in L['log']]
    ax[0].plot(it, [r['den'] for r in L['log']], label=f'DDPM-{v}')
    if v != 'A': ax[1].plot(it, [r['pres'] for r in L['log']], label=f'DDPM-{v}')
    rows.append({'variante': v, 'paramètres': L['params'], 'itérations': L['args']['iters'], 'durée (min)': L['seconds'] / 60})
ax[0].set_yscale('log'); ax[0].set_title('perte de débruitage'); ax[1].set_title('perte de préservation hors masque')
for a in ax: a.set_xlabel('itération'); a.legend()
plt.tight_layout(); plt.show()
pd.DataFrame(rows).set_index('variante')"""),
md("### Génération en direct\nOn recharge les poids EMA des trois variantes et on génère des défauts sur des patchs de **validation** (jamais vus), avec DDIM 50 pas."),
code("""rng = random.Random(7)
Xv = C.load_cache('grid', 'val')
xs, ms = [], []
for k in range(4):
    xs.append(C.random_patch(Xv, rng)); ms.append(C.random_mask(rng, 'blobs' if k % 2 else 'lines')[0])
diff = Diffusion(dev=dev)
outs = {}
for v in 'ABC':
    model = load_model(v, dev)
    outs[v] = sample(model, diff, xs, ms, dev, steps=50, eta=1.0, seed=0)
fig, ax = plt.subplots(4, 5, figsize=(12, 10))
for i in range(4):
    for j, (t, im) in enumerate([('sain', xs[i]), ('masque', ms[i])] + [(f'DDPM-{v}', outs[v][i]) for v in 'ABC']):
        ax[i, j].imshow(im, cmap='gray' if t == 'masque' else None); ax[i, j].set_title(t); ax[i, j].axis('off')
plt.tight_layout(); plt.show()"""),
md("## 4. Ablation A / B / C (patchs de validation)\n*Hors masque* : erreur absolue moyenne hors du masque, sur la sortie brute (plus bas = masque mieux respecté). *Intensité* : changement moyen dans le masque. *Diversité* : distance moyenne entre 8 tirages pour le même (x, m), en L1 et LPIPS (AlexNet, évaluation seulement)."),
code("""rows = []
for v in 'ABC':
    G = json.load(open(f'outputs/gen/{v}/gen_metrics.json'))
    for c in C.CATS:
        for f in ('lines', 'blobs'):
            r = G[c][f]
            rows.append({'variante': f'DDPM-{v}', 'cat': c, 'masque': f, 'hors masque ↓': r['out_mask_mae'],
                         'intensité': r['in_mask_intensity'], 'div. L1': r['div_l1_ddpm'], 'LPIPS': r['lpips_ddpm'],
                         'quasi-doublons val. (%)': 100 * r['near_dup_rate']})
            if v == 'C':
                rows.append({'variante': 'Procédural', 'cat': c, 'masque': f, 'hors masque ↓': 0.0,
                             'intensité': r['proc_in_mask_intensity'], 'div. L1': r['div_l1_proc'], 'LPIPS': r['lpips_proc'],
                             'quasi-doublons val. (%)': np.nan})
gen = pd.DataFrame(rows)
gen.pivot_table(index=['cat', 'masque'], columns='variante', values='hors masque ↓')"""),
code("""gen.set_index(['variante', 'cat', 'masque']).sort_index()"""),
md("**Lecture** : B réduit l'erreur hors masque d'environ 35 % mais rend les défauts pâles et peu variés ; C rétablit l'intensité et la diversité en gardant une erreur hors masque sous A : **meilleur compromis**. Le DDPM reste moins varié que l'opérateur procédural (LPIPS)."),
md("## 5. Dataset généré\nPour chaque variante et catégorie, un pool de **768 défauts** générés sur des patchs du *train* (`outputs/gen/{A,B,C}/{cat}_train_pool.npz` : `x` patch sain, `m` masque, `y` défaut généré). Ce sont ces images qui entraînent le segmenteur. Ces pools sont aussi fournis en PNG dans l'archive `IndustryGuardGen_dataset_genere.zip` (non versionnée : patchs dérivés de MVTec AD, licence non commerciale)."),
code("""rows = []
for v in 'ABC':
    for c in C.CATS:
        d = np.load(f'outputs/gen/{v}/{c}_train_pool.npz')
        rows.append({'variante': v, 'cat': c, 'images': len(d['y']), 'taille': 'x'.join(map(str, d['y'].shape[1:])),
                     'traits': int((d['family'] == 'lines').sum()), 'taches': int((d['family'] == 'blobs').sum()),
                     'couverture masque (%)': 100 * d['m'].mean()})
display(pd.DataFrame(rows).set_index(['variante', 'cat']))
d = np.load('outputs/gen/C/tile_train_pool.npz'); g = np.load('outputs/gen/C/grid_train_pool.npz')
fig, ax = plt.subplots(3, 8, figsize=(14, 5.5))
for j in range(8):
    src = g if j < 4 else d; k = 3 * j
    ax[0, j].imshow(src['x'][k]); ax[1, j].imshow(src['m'][k], cmap='gray'); ax[2, j].imshow(src['y'][k])
for a, t in zip(ax[:, 0], ['sain x', 'masque m', 'DDPM-C y']): a.set_ylabel(t)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
plt.suptitle('Extraits du dataset généré (DDPM-C ; 4 grid, 4 tile)'); plt.tight_layout(); plt.show()"""),
md("## 6. Contrôle de mémorisation\nPlus proche voisin dans l'espace des caractéristiques AlexNet (distance cosinus) entre 280 sorties par variante et une banque de 2048 défauts d'entraînement ; seuil de quasi-doublon = 1er centile mesuré sur la validation (≈ 1 % attendu par hasard)."),
code("""M = json.load(open('outputs/memorization.json'))
rows = []
for c in C.CATS:
    for v in 'ABC':
        r = M[c][v]
        rows.append({'cat': c, 'variante': f'DDPM-{v}', 'dist. NN moyenne': r['nn_mean'], 'dist. NN min': r['nn_min'],
                     'réf. validation': M[c]['val_proc_nn_mean'], 'quasi-doublons (%)': 100 * r['near_dup_rate']})
pd.DataFrame(rows).set_index(['cat', 'variante'])"""),
md("Les taux (3,6–6,4 %) dépassent 1 % car 256 des 280 sorties partent de patchs du *train*, présents dans la banque : la texture hors masque est partagée par construction. Sur des patchs de validation seulement, le taux en pixels de DDPM-C est de 0,8–1,6 % (section 4) : **pas de copie**."),
md("## 7. Utilité en aval : segmentation des vrais défauts\nSegmenteur U-Net léger (0,49 M param.), même architecture, mêmes images saines et même budget (1000 itérations) pour chaque condition, **3 graines**. Évaluation uniquement sur le **test officiel MVTec AD**. Ensemble : AUROC pixel des cartes moyennées sur les graines, IC 95 % par bootstrap (300 rééchantillonnages)."),
code("""LAB = {'proc': '(A) sain + procédural', 'proc_aug': '(B) A + aug. classiques', 'proc_ddpm_C_r0.5': '(C) A + DDPM-C 50 %',
       'proc_aug_ddpm_C_r0.5': "(C') B + DDPM-C 50 %", 'proc_aug_ddpm_C_r0.25': "(C') B + DDPM-C 25 %",
       'proc_aug_ddpm_A_r0.5': 'B + DDPM-A 50 %'}
Sg = json.load(open('outputs/summary_seg.json'))
rows = []
for c in C.CATS:
    for k, lab in LAB.items():
        r = Sg[f'{c}/{k}']
        rows.append({'cat': c, 'condition': lab, 'AUROC pixel': f"{r['pixel_auroc']:.3f} ± {r['pixel_auroc_std']:.3f}",
                     'AUROC ens. [IC 95 %]': f"{r['ens_pixel_auroc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]",
                     'AUROC image': f"{r['image_auroc']:.3f} ± {r['image_auroc_std']:.3f}", 'IoU': f"{r['iou']:.3f} ± {r['iou_std']:.3f}",
                     'graines': r['n_seeds']})
pd.DataFrame(rows).set_index(['cat', 'condition'])"""),
code("""fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for a, c in zip(ax, C.CATS):
    keys = list(LAB); y = np.arange(len(keys))
    e = np.array([Sg[f'{c}/{k}']['ens_pixel_auroc'] for k in keys])
    lo = np.array([Sg[f'{c}/{k}']['ci'][0] for k in keys]); hi = np.array([Sg[f'{c}/{k}']['ci'][1] for k in keys])
    best = 'proc_aug_ddpm_C_r0.25' if c == 'grid' else 'proc'
    col = ['#A8520F' if k == best else '#8A949C' for k in keys]
    a.barh(y, e - 0.8, left=0.8, color=col, xerr=[e - lo, hi - e], capsize=4)
    a.set_yticks(y, [LAB[k] for k in keys]); a.invert_yaxis(); a.set_xlim(0.8, 1.0)
    a.set_title(f'{c} — AUROC pixel d\\'ensemble, IC 95 %'); a.set_xlabel('AUROC pixel')
plt.tight_layout(); plt.show()"""),
md("**Lecture** : sur **grid**, B + 25 % de DDPM-C atteint 0,919 [0,900 ; 0,939], intervalle disjoint de B (0,867 [0,838 ; 0,896]) : gain significatif. Sur **tile**, le procédural seul (0,972) reste le meilleur ; aucune condition ne l'améliore."),
code("""rows = []
for c in C.CATS:
    for t in Sg[f'{c}/proc']['per_type']:
        row = {'cat': c, 'type': t}
        for k, lab in [('proc', 'A'), ('proc_aug', 'B'), ('proc_aug_ddpm_C_r0.5', "C'")]:
            row[f'AUROC {lab}'] = Sg[f'{c}/{k}']['per_type_auroc'][t]
            row[f'IoU {lab}'] = Sg[f'{c}/{k}']['per_type'][t]
        rows.append(row)
pd.DataFrame(rows).set_index(['cat', 'type'])"""),
md("""## Conclusion

| Question | Réponse |
|---|---|
| **Q1** — les pertes B/C améliorent-elles la localité ? | Oui : B −35 % d'erreur hors masque ; C garde des défauts forts et variés (meilleur compromis). |
| **Q2** — le DDPM apporte-t-il plus que le procédural ? | En partie : défauts mieux fondus dans la texture, mais moins variés. |
| **Q3** — les défauts DDPM aident-ils à détecter les vrais défauts ? | Sur grid oui (0,919 vs 0,867, significatif) ; sur tile non (procédural 0,972). |

Recommandation : utiliser les défauts DDPM comme **complément minoritaire (~25 %)** des défauts procéduraux, pas comme remplacement.
Limites (détaillées dans l'article) : variante P, une seule graine par générateur, résolution 256 px, seuil réglé sur des défauts procéduraux."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                   "language_info": {"name": "python"}})
os.chdir(ROOT)
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": ROOT}}).execute()
out = os.path.join(ROOT, "notebooks", "IndustryGuardGen_resultats.ipynb")
nbf.write(nb, out)
print("écrit :", out)
