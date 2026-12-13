#!/bin/bash
# Pipeline complet IndustryGuard Gen (ordre d'exécution utilisé pour le rapport).
set -e
cd "$(dirname "$0")/src"
PY=../.venv/bin/python
$PY -c "import common as C; C.make_splits(); C.build_cache()"
# 1. Générateurs A / B / C (même budget)
for v in A B C; do $PY ddpm.py --variant $v --iters 2000; done
# 2. Pools de défauts + métriques du générateur
for v in A B C; do $PY gen.py --variant $v --n_pool 768; done
# 3. Segmenteur aval : 3 graines x 2 catégories
for seed in 0 1 2; do for cat in grid tile; do
  $PY segment.py --cat $cat --cond proc --seed $seed --iters 1000
  $PY segment.py --cat $cat --cond proc_aug --seed $seed --iters 1000
  $PY segment.py --cat $cat --cond proc_ddpm --gen C --ratio 0.5 --seed $seed --iters 1000
  $PY segment.py --cat $cat --cond proc_aug_ddpm --gen C --ratio 0.5 --seed $seed --iters 1000
  $PY segment.py --cat $cat --cond proc_aug_ddpm --gen C --ratio 0.25 --seed $seed --iters 1000
  $PY segment.py --cat $cat --cond proc_aug_ddpm --gen A --ratio 0.5 --seed $seed --iters 1000
done; done
# 4. Mémorisation (espace AlexNet) + tableaux et figures du rapport
$PY memorization.py
$PY analyze.py
