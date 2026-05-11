#!/usr/bin/env bash
set -e

python main.py \
  --model_name EFDL_REBUTTAL_PHASE5 \
  --epoch 50 \
  --max_len 170 \
  --early_stop 3 \
  --language en \
  --root_path ./data/en \
  --batchsize 64 \
  --seed 2018 \
  --gpu 0 \
  --emb_dim 768 \
  --co_attention_dim 300 \
  --lr 7e-5 \
  --save_log_dir ./logs \
  --save_param_dir ./param_model \
  --param_log_dir ./logs/param \
  --tensorboard_dir ./logs/tensorlog \
  --bert_path ./bert-base-uncased \
  --data_type rationale \
  --data_name en-arg \
  --llm_judgment_predictor_weight 1.2 \
  --rationale_usefulness_evaluator_weight 2 \
  --kd_loss_weight 1
