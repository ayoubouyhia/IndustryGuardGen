#!/bin/bash
# Conditions A (proc) et B (proc_aug) : 2 catégories x 3 graines
cd "$(dirname "$0")/src"
for seed in 0 1 2; do for cat in grid tile; do for cond in proc proc_aug; do
  ../.venv/bin/python segment.py --cat $cat --cond $cond --seed $seed --iters 1000
done; done; done
