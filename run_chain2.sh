#!/bin/bash
# Orchestration utilisée le jour J (même contenu que run_all.sh, ordonnancé pour partager le GPU).
cd "$(dirname "$0")/src"
PY=../.venv/bin/python
L=../outputs/logs
while pgrep -f "ddpm.py --variant A" > /dev/null; do sleep 10; done
( $PY ddpm.py --variant B --iters 2000 > $L/ddpm_B.log 2>&1; $PY ddpm.py --variant C --iters 2000 > $L/ddpm_C.log 2>&1 ) &
TRAIN=$!
while [ ! -f ~/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth ]; do sleep 10; done
$PY gen.py --variant A --n_pool 768 --lpips > $L/gen_A.log 2>&1
for seed in 0 1 2; do for cat in grid tile; do
  $PY segment.py --cat $cat --cond proc_aug_ddpm --gen A --ratio 0.5 --seed $seed --iters 1000 >> $L/seg_ddpm.log 2>&1
done; done
wait $TRAIN
$PY gen.py --variant B --n_pool 768 --lpips > $L/gen_B.log 2>&1 &
$PY gen.py --variant C --n_pool 768 --lpips > $L/gen_C.log 2>&1
wait
run() { $PY segment.py --cat $1 --cond $2 --gen C --ratio $3 --seed $4 --iters 1000 >> $L/seg_ddpm.log 2>&1; }
for seed in 0 1 2; do
  for cat in grid tile; do
    run $cat proc_ddpm 0.5 $seed &
    run $cat proc_aug_ddpm 0.5 $seed &
    run $cat proc_aug_ddpm 0.25 $seed
    wait
  done
done
echo DONE >> $L/seg_ddpm.log
