#!/bin/bash
set -eu    # -e: exit on error, -u: unset vars are errors, -o pipefail: catch errors in pipelines

# ─── Experiment ID ───────────────────────────────────────────────────────────────
EXP_ID=$(date +'%Y%m%d_%H%M%S')

# ─── Rendez-vous for DDP ─────────────────────────────────────────────────────────
HOST='127.0.0.1'
PORT='29500'          # common PyTorch DDP port; make sure it's free

# ─── GPU COUNT (auto) ────────────────────────────────────────────────────────────
NUM_GPU=$(nvidia-smi --query-gpu=index \
         --format=csv,noheader | wc -l)

# ─── LOG & OUTPUT DIRECTORIES ────────────────────────────────────────────────────
mkdir -p logs results2

# ─── LAUNCH ─────────────────────────────────────────────────────────────────────
python -u train.py \
  --config       configs/train.yaml \
  --output_dir   results2 \
  --checkpoint   ALBEF_4M.pth \
  --launcher     pytorch \
  --rank         0 \
  --log_num      "${EXP_ID}" \
  --dist-url     "tcp://${HOST}:${PORT}" \
  --dist-backend nccl \
  --world_size   "${NUM_GPU}" \
  --token_momentum \
  --model_save_epoch 100 \
2>&1 | tee logs/train_results2.log

