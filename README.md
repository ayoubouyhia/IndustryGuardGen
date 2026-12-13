# IndustryGuard Gen — défauts industriels localisés par diffusion conditionnelle d'inpainting

Projet du module *IA générative visuelle* (fiche 03), filière IA & Data Engineering.
Groupe : Ayoub Ouyhia, Anas Laouiej, Aya El Haddad, Habib Bousellam, Safaa Nour.

Un DDPM conditionnel (U-Net, entraîné **depuis zéro**) reçoit une texture saine `x`, un masque `m`
et génère un défaut **uniquement dans `m`**. On mesure ensuite si ces défauts aident un segmenteur
léger à localiser les **vrais** défauts de MVTec AD (catégories `grid` et `tile`, variante P).

## Arborescence

```
src/
  download_data.py   téléchargement de grid + tile (miroir HF de MVTec AD)
  common.py          partitions, cache 256 px, masques et défauts procéduraux
  ddpm.py            U-Net + diffusion + entraînement des variantes A / B / C
  gen.py             pool de défauts DDPM + métriques du générateur
  segment.py         segmenteur aval + évaluation sur le test réel
  memorization.py    plus proches voisins (caractéristiques AlexNet), quasi-doublons
  analyze.py         agrégation, IC bootstrap, tableaux LaTeX, figures
run_all.sh           pipeline complet dans l'ordre (séquentiel)
run_chain2.sh        ordonnancement réellement utilisé (jobs parallèles sur le GPU)
run_seg_baselines.sh segmenteurs A/B (3 graines)
data/splits.json     partitions figées (listes de fichiers)
outputs/
  ddpm/{A,B,C}/      checkpoints EMA + journaux d'entraînement
  gen/{A,B,C}/       pools générés (.npz) + gen_metrics.json
  seg/<cat>/<cond>/  résultats par graine (.json) + cartes de test
  summary_seg.json   résultats agrégés
notebooks/           notebook de résultats exécuté (IndustryGuardGen_resultats.ipynb) + script qui le construit
report/              article LaTeX (anglais, format IEEE) ; IndustryGuardGen_overleaf.zip à importer dans Overleaf
IndustryGuardGen_article.pdf  article compilé
DATA_CARD.md         fiche de données des sorties générées
REPARTITION.md       répartition du travail entre les 5 membres
```

## Reproduire

```bash
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/download_data.py grid tile
./run_all.sh
```

Matériel utilisé : Apple M2 (16 Go, backend PyTorch MPS). Temps mesurés dans
`outputs/ddpm/*/train_log.json` et `outputs/seg/**/seed*.json` (`train_sec`).

## Protocole (résumé)

* Partitions figées **avant** toute synthèse : train sain officiel → train 85 % / val 15 % par image (graine 0).
  Le test officiel n'est utilisé que pour l'évaluation finale (jamais pour un seuil ou un hyperparamètre).
* Générateur : variantes A (référence, image saine + masque concaténés), B (+ préservation hors masque),
  C (+ pondération de la perte dans le masque) ; même budget (2000 it. × 32), même graine, mêmes données.
* Segmenteur : (A) sain + procédural, (B) + augmentations classiques, (C) + défauts DDPM (ratios 25 % et 50 %),
  3 graines par condition, seuil choisi sur la validation procédurale.

## Licence et données

MVTec AD est sous licence CC BY-NC-SA 4.0 : les images sources **ne sont pas redistribuées** ;
`data/` et les pools `.npz` (qui contiennent des patchs dérivés) sont exclus de tout dépôt public.

## Code repris et assistance IA (déclaration)

* Aucun poids préentraîné n'est utilisé dans le générateur ni dans le segmenteur.
* L'architecture U-Net/diffusion s'inspire de la structure de `lucidrains/denoising-diffusion-pytorch`
  (ressource citée dans la fiche) mais a été réécrite et simplifiée dans `src/ddpm.py`.
* Le code et une première version du rapport ont été produits avec l'assistance d'un outil d'IA générative
  (Claude, Anthropic), puis relus, exécutés et validés par le groupe. Les résultats chiffrés proviennent
  exclusivement de l'exécution des scripts de ce dépôt.
