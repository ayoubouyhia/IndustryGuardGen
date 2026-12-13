# Fiche de données — défauts synthétiques IndustryGuard Gen

| Champ | Valeur |
|---|---|
| Nom | IndustryGuard Gen — pools de défauts DDPM (variantes A, B, C) |
| Fichiers | `outputs/gen/{A,B,C}/{grid,tile}_train_pool.npz` ; exemples de validation `*_val_examples.npz` ; métriques `gen_metrics.json` |
| Contenu d'un pool | `x` patch sain (uint8, 64×64×3) ; `m` masque binaire (uint8, 64×64) ; `y` patch généré (uint8) ; `family` (`lines` / `blobs`) |
| Effectif | 768 patchs par catégorie et par variante (pools d'entraînement) ; 2×128 patchs de validation par catégorie pour les métriques |
| Source | MVTec AD (Bergmann et al., 2019/2021), catégories `grid` et `tile`, **train sain uniquement** ; licence CC BY-NC-SA 4.0 |
| Prétraitement | RGB, redimensionnement 256×256 (Lanczos) ; patchs aléatoires 64×64 |
| Partition | Pools tirés **uniquement** de `data/splits.json[cat]["train"]` ; métriques sur `["val"]` ; aucun patch du test |
| Générateur | DDPM conditionnel (U-Net 1,63 M param., entraîné depuis zéro, 2000 it. × 32, EMA 0,999) ; entrée `[y_t, x, m]` |
| Échantillonnage | DDIM 50 pas, η = 1, graine du générateur aléatoire PyTorch = 1 (pools), 2 (validation), 100+j (diversité) |
| Masques | procéduraux : traits fins (1–3 polylignes, 1–3 px) ou taches (1–3 polygones, rayon 4–13 px), cf. `src/common.py` |
| Usage prévu | augmentation de données pour la segmentation de défauts de texture ; recherche et enseignement |
| Usage non prévu | évaluation de systèmes réels de contrôle qualité ; toute utilisation commerciale (licence NC) ; présentation comme vrais défauts |
| Limites connues | supervision procédurale (variante P) : le générateur imite l'opérateur procédural, pas de vrais défauts ; résolution 64 px ; défauts parfois faibles ou débordant légèrement du masque (voir métriques hors masque) ; l'opérateur procédural peut appliquer des teintes colorées (violet, vert) sur la catégorie grid, qui est en niveaux de gris, et le DDPM les reproduit (Fig. 4 de l'article) : ces défauts ne sont pas physiquement plausibles pour une grille métallique |
| Redistribution | **interdite hors cadre du cours** : les patchs `x` sont dérivés d'images MVTec AD sous licence non commerciale |
| Responsable | Safaa Nour |
