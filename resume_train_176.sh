#!/usr/bin/env bash
# ─── Experiment ID ───────────────────────────────────────────────────────────────
EXPID=$(date +"%Y%m%d_%H%M%S")

# ─── Rendezvous & GPUs ────────────────────────────────────────────────────────────
HOST='127.0.0.1'
PORT='1'                                   
            
NUM_GPU=2                                  

# ─── Launch distributed training with resume ─────────────────────────────────────
python train.py \
  --config       results/log20250617_172054/config.yaml \
  --output_dir   results \
  --resume       results/log20250617_172054/checkpoint_best.pth \
  --launcher     pytorch \
  --rank         0 \
  --world_size   $NUM_GPU \
  --dist-url     tcp://${HOST}:1003${PORT} \
  --dist-backend nccl \
  --log_num      ${EXPID} \
  --token_momentum \
  --model_save_epoch 100 \
2>&1 | tee logs/train_resume_${EXPID}.log

