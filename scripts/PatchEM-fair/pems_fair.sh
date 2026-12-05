#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/PatchEM-fair/pems_fair.sh
#   bash scripts/PatchEM-fair/pems_fair.sh PEMS03 PEMS08
#   SEEDS="2021 2022 2023" bash scripts/PatchEM-fair/pems_fair.sh

GPUS="${GPUS:-0}"
GPUS=$(echo "$GPUS" | tr -d ' ')
IFS=',' read -r -a GPU_ARRAY <<< "$GPUS"
num_gpus=${#GPU_ARRAY[@]}
export CUDA_VISIBLE_DEVICES="$GPUS"

model_name=DaTa
seeds=(${SEEDS:-2021})

# By default, run all four PEMS datasets.
datasets=(PEMS03 PEMS04 PEMS07 PEMS08)
if [ "$#" -gt 0 ]; then
    datasets=("$@")
fi

mkdir -p logs/pems

if [ "$num_gpus" -gt 1 ]; then
    device_args=(--use_multi_gpu --gpu 0 --devices "$GPUS")
else
    device_args=(--gpu 0)
fi

for dataset in "${datasets[@]}"; do
    case "$dataset" in
        PEMS03)
            root_path_name=./dataset/PEMS/
            data_path_name=PEMS03.npz
            model_id_name=PEMS03
            enc_in=358
            batch_size=64
            ;;
        PEMS04)
            root_path_name=./dataset/PEMS/
            data_path_name=pems04.npz
            model_id_name=PEMS04
            enc_in=307
            batch_size=64
            ;;
        PEMS07)
            root_path_name=./dataset/PEMS/
            data_path_name=pems07.npz
            model_id_name=PEMS07
            enc_in=883
            batch_size=32
            ;;
        PEMS08)
            root_path_name=./dataset/PEMS/
            data_path_name=pems08.npz
            model_id_name=PEMS08
            enc_in=170
            batch_size=64
            ;;
        *)
            echo "Unknown PEMS dataset: $dataset"
            exit 1
            ;;
    esac

    seq_len=336
    patch_len=16
    stride=8

    pred_lens=(12 24 36 48)

    d_model=128
    d_layers=2
    e_layers=1
    dropout=0.2
    head_dropout=0.1
    train_epochs=100
    patience=10
    learning_rate=0.0001
    alpha_init=0.5
    alpha=0.5
    learnable_alpha=0

    # 修改点：开启 ps_loss 并设置 lambda
    use_ps_loss=1
    ps_lambda=3.0

    echo "=== Running ${dataset}: channels=${enc_in}, batch=${batch_size} ==="

    for pred_len in "${pred_lens[@]}"; do
        for random_seed in "${seeds[@]}"; do
            log_file="logs/pems/${model_name}_${model_id_name}_sl${seq_len}_pl${pred_len}_seed${random_seed}.log"

            echo "Dataset=${dataset}, pred_len=${pred_len}, seed=${random_seed}"

            python -u run_longExp.py \
                --random_seed "$random_seed" \
                --is_training 1 \
                --root_path "$root_path_name" \
                --data_path "$data_path_name" \
                --model_id "${model_id_name}_${seq_len}_${pred_len}" \
                --model "$model_name" \
                --data PEMS \
                --features M \
                --seq_len "$seq_len" \
                --label_len 0 \
                --pred_len "$pred_len" \
                --enc_in "$enc_in" \
                --e_layers "$e_layers" \
                --d_layers "$d_layers" \
                --d_model "$d_model" \
                --dropout "$dropout" \
                --head_dropout "$head_dropout" \
                --patch_len "$patch_len" \
                --stride "$stride" \
                --des Exp \
                --train_epochs "$train_epochs" \
                --patience "$patience" \
                --loss_flag 2 \
                --itr 1 \
                --batch_size "$batch_size" \
                --learning_rate "$learning_rate" \
                --lradj TST \
                --pct_start 0.3 \
                --use_ps_loss "$use_ps_loss" \
                --ps_lambda "$ps_lambda" \
                --patch_len_threshold 24 \
                --alpha_init "$alpha_init" \
                --alpha "$alpha" \
                --learnable_alpha "$learnable_alpha" \
                --use_decomp 1 \
                "${device_args[@]}" \
                > "$log_file" 2>&1

            echo "Completed: $log_file"
        done
    done
done

echo "All PEMS CI experiments completed."