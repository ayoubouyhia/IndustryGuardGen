# Répartition du travail — IndustryGuard Gen

Cohérente avec la section *Author Contributions* de l'article (`report/sections/body.tex`).
Chaque membre est responsable de ses modules : il doit pouvoir les expliquer à l'oral et les faire évoluer
depuis **son propre compte GitHub** (commits à son nom).

| Membre | Partie | Fichiers dont il/elle est responsable | Section(s) de l'article |
|---|---|---|---|
| **Ayoub Ouyhia** | Coordination, générateur DDPM (U-Net, diffusion, variantes A/B/C, entraînement) | `src/ddpm.py`, `run_all.sh`, `run_chain2.sh`, `outputs/ddpm/` | Method (architecture, variantes), Fig. 2 et 3 |
| **Anas Laouiej** | Données MVTec AD, partitions figées, masques et défauts procéduraux, contrôle des fuites | `src/download_data.py`, `src/common.py`, `data/splits.json` (régénérable) | Data and Protocol, Tab. I, Fig. 1 |
| **Aya El Haddad** | Segmenteur aval, protocole d'évaluation (3 graines, seuil sur validation, IC bootstrap) | `src/segment.py`, `run_seg_baselines.sh`, `outputs/seg/`, partie tableaux de `src/analyze.py` | Results — downstream utility, Tab. III et IV, Fig. 7 |
| **Habib Bousellam** | Génération des pools, métriques du générateur (hors masque, diversité, LPIPS), mémorisation, figures | `src/gen.py`, `src/memorization.py`, partie figures de `src/analyze.py`, `outputs/gen/` | Results — generator ablation et memorisation, Tab. II, Fig. 4, 5, 6 |
| **Safaa Nour** | État de l'art, introduction, discussion/limites/conclusion, fiche de données, relecture | `DATA_CARD.md`, `README.md`, `report/sections/intro.tex`, `report/sections/discussion.tex`, `report/sections/abstract.tex` | Abstract, Introduction, Related Work, Discussion, Limitations, Conclusion |

## Ce que chacun fait avant le rendu (depuis son compte)

1. Cloner le dépôt, relire **ses** fichiers et **ses** sections de l'article.
2. Faire au moins un commit utile sur sa partie (corrections, commentaires dans le code, précisions dans
   l'article), avec un message clair, par ex. `segment.py : documente le choix du seuil sur validation`.
3. Préparer 2–3 minutes d'oral sur sa partie : ce qui a été fait, les chiffres clés, les limites.

## Chiffres clés à connaître par partie

* **Générateur (Ayoub)** : U-Net 1,63 M param., 2000 it. × 32, DDIM 50 pas ; B : −35 % d'erreur hors masque ; C : meilleur compromis.
* **Données (Anas)** : grid 224/40/78, tile 196/34/117 (train/val/test) ; variante P, aucun vrai défaut vu à l'entraînement.
* **Segmenteur (Aya)** : 0,49 M param., 1000 it., 3 graines ; grid : B + 25 % DDPM-C = 0,919 [0,900 ; 0,939] vs B 0,867 [0,838 ; 0,896] ; tile : procédural seul meilleur (0,972).
* **Métriques (Habib)** : diversité LPIPS DDPM-C 0,061–0,123 < procédural 0,127–0,195 ; quasi-doublons 3,6–6,4 %, pas de copie.
* **Rédaction (Safaa)** : réponses Q1 (oui), Q2 (partiellement), Q3 (pas de gain général) ; limites : variante P, une graine générateur, équité des données, 256 px.

## Assistance IA

Le code et le premier jet de l'article ont été produits avec l'assistance d'un outil d'IA générative,
comme déclaré dans le README (exigence de la consigne). Chaque membre doit avoir compris sa partie.
