#!/bin/bash
set -e

GPUS="${GPUS:-0}"
GPUS=$(echo "$GPUS" | tr -d ' ')
IFS=',' read -r -a GPU_ARRAY <<< "$GPUS"
num_gpus=${#GPU_ARRAY[@]}
export CUDA_VISIBLE_DEVICES="$GPUS"

model_name=DaTa
random_seed=2021
seq_len=336
alpha_init=0.5
alpha=0.5
learnable_alpha=0

datasets=(ETTh1 ETTh2 ETTm1 ETTm2 Weather Electricity Traffic Solar)
if [ $# -gt 0 ]; then
  datasets=("$@")
fi

for dataset in "${datasets[@]}"; do
  case "$dataset" in
    ETTh1|ETTh2|ETTm1|ETTm2)
      root_path_name=./dataset/ETT-small/
      data_path_name=$dataset.csv
      model_id_name=$dataset
      data_name=$dataset
      enc_in=7
      ;;
    Weather)
      root_path_name=./dataset/weather
      data_path_name=weather.csv
      model_id_name=weather
      data_name=custom
      enc_in=21
      ;;
    Electricity)
      root_path_name=./dataset/electricity
      data_path_name=electricity.csv
      model_id_name=Electricity
      data_name=custom
      enc_in=321
      ;;
    Traffic)
      root_path_name=./dataset/traffic/
      data_path_name=traffic.csv
      model_id_name=traffic
      data_name=custom
      enc_in=862
      ;;
    Solar)
      root_path_name=./dataset/solar/
      data_path_name=solar_AL.txt
      model_id_name=solar
      data_name=solar
      enc_in=137
      ;;
    *)
      echo "unknown dataset: $dataset"
      continue
      ;;
  esac

  case "$dataset" in
    ETTh1)
      d_layers=4; d_model=256; batch_size=1024; train_epochs=100
      head_dropout=0.1; ps_lambda=10.0; extra_schedule=""
      ;;
    ETTh2)
      d_layers=4; d_model=256; batch_size=1024; train_epochs=100
      head_dropout=0.1; ps_lambda=3.0; extra_schedule=""
      ;;
    ETTm1)
      d_layers=3; d_model=128; batch_size=2048; train_epochs=100
      head_dropout=0.1; ps_lambda=3.0; extra_schedule="--lradj TST --pct_start 0.4"
      ;;
    ETTm2)
      d_layers=3; d_model=128; batch_size=1024; train_epochs=100
      head_dropout=0.1; ps_lambda=3.0; extra_schedule="--lradj TST --pct_start 0.4"
      ;;
    Weather)
      d_layers=4; d_model=256; batch_size=512; train_epochs=100
      head_dropout=0.1; ps_lambda=3.0; extra_schedule=""
      ;;
    Electricity)
      d_layers=3; d_model=128; batch_size=128; train_epochs=200
      head_dropout=0.1; ps_lambda=3.0; extra_schedule="--lradj TST --pct_start 0.2"
      ;;
    Traffic)
      d_layers=3; d_model=256; batch_size=24; train_epochs=200
      head_dropout=0.1; ps_lambda=0.7; extra_schedule="--lradj TST --pct_start 0.2"
      ;;
    Solar)
      d_layers=4; d_model=128; batch_size=32; train_epochs=200
      head_dropout=0.1; ps_lambda=3.0; extra_schedule=""
      ;;
  esac

  total_batch_size=$((batch_size * num_gpus))
  mkdir -p logs/fair

  echo "=== running $dataset ==="
  for pred_len in 96 192 336 720; do
    python -u run_longExp.py \
      --random_seed "$random_seed" \
      --is_training 1 \
      --root_path "$root_path_name" \
      --data_path "$data_path_name" \
      --model_id "${model_id_name}_${seq_len}_${pred_len}" \
      --model "$model_name" \
      --data "$data_name" \
      --features M \
      --seq_len "$seq_len" \
      --pred_len "$pred_len" \
      --enc_in "$enc_in" \
      --e_layers 1 \
      --d_layers "$d_layers" \
      --d_model "$d_model" \
      --dropout 0.2 \
      --head_dropout "$head_dropout" \
      --patch_len 16 \
      --stride 8 \
      --des Exp \
      --train_epochs "$train_epochs" \
      --patience 10 \
      --loss_flag 2 \
      --itr 1 \
      --batch_size "$total_batch_size" \
      --learning_rate 0.0001 \
      --use_multi_gpu \
      --gpu 0 \
      --devices "$GPUS" \
      --use_ps_loss 1 \
      --ps_lambda "$ps_lambda" \
      --patch_len_threshold 24 \
      --alpha_init "$alpha_init" \
      --alpha "$alpha" \
      --learnable_alpha "$learnable_alpha" \
      $extra_schedule \
      > "logs/fair/${model_name}_${model_id_name}_sl${seq_len}_pl${pred_len}_seed${random_seed}.log" \
      || echo "FAILED $dataset pred_len=$pred_len"
  done
done
