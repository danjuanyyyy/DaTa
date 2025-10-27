if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/bestall" ]; then
    mkdir ./logs/bestall
fi

model_name=PatchV65

root_path_name=./dataset/ETT-small/
data_path_name=ETTm2.csv
model_id_name=ETTm2
data_name=ETTm2
use_ps_loss=1
random_seed=2021

if [ "$use_ps_loss" -eq 0 ]; then
    loss_name=MSE
else
    loss_name=PS
fi

# pred_len=96, ps_lambda=3.0
pred_len=96
seq_len=336
ps_lambda=7.0
python -u run_longExp.py \
    --random_seed $random_seed \
    --is_training 1 \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id $model_id_name'_'$seq_len'_'$pred_len \
    --model $model_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --e_layers 1\
    --d_layers 4\
    --d_model 256 \
    --dropout 0.2\
    --head_dropout 0\
    --patch_len 16\
    --stride 8\
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.4 \
    --itr 1 \
    --batch_size 2048 \
    --learning_rate 0.0001 \
    --use_ps_loss "$use_ps_loss" \
    --ps_lambda "$ps_lambda" \
    --patch_len_threshold 24 \
    --alpha_init 0.3\
    >logs/bestall/$model_name'_'$model_id_name'_pl'$pred_len'_sl'$seq_len'_lambda'$ps_lambda.log

# pred_len=192, ps_lambda=10.0
pred_len=192
seq_len=336
ps_lambda=3.0
python -u run_longExp.py \
    --random_seed $random_seed \
    --is_training 1 \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id $model_id_name'_'$seq_len'_'$pred_len \
    --model $model_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --e_layers 1\
    --d_layers 3\
    --d_model 128 \
    --dropout 0.2\
    --head_dropout 0\
    --patch_len 16\
    --stride 8\
    --use_var_proj 0\
    --reduced_nvals 7\
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.4 \
    --itr 1 \
    --batch_size 2048 \
    --learning_rate 0.0001 \
    --use_ps_loss "$use_ps_loss" \
    --ps_lambda "$ps_lambda" \
    --patch_len_threshold 24 \
    --alpha_init 0.2\
    >logs/bestall/$model_name'_'$model_id_name'_pl'$pred_len'_sl'$seq_len'_lambda'$ps_lambda.log

# pred_len=336, ps_lambda=10.0
pred_len=336
seq_len=336
ps_lambda=3.0
python -u run_longExp.py \
    --random_seed $random_seed \
    --is_training 1 \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id $model_id_name'_'$seq_len'_'$pred_len \
    --model $model_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --e_layers 1\
    --d_layers 2\
    --d_model 128 \
    --dropout 0.2\
    --head_dropout 0\
    --patch_len 16\
    --stride 8\
    --use_var_proj 0\
    --reduced_nvals 7\
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.4 \
    --itr 1 \
    --batch_size 1024 \
    --learning_rate 0.0001 \
    --use_ps_loss "$use_ps_loss" \
    --ps_lambda "$ps_lambda" \
    --patch_len_threshold 24 \
    --alpha_init 0.7\
    >logs/bestall/$model_name'_'$model_id_name'_pl'$pred_len'_sl'$seq_len'_lambda'$ps_lambda.log

# pred_len=720, ps_lambda=10.0
pred_len=720
seq_len=720
ps_lambda=10.0
python -u run_longExp.py \
    --random_seed $random_seed \
    --is_training 1 \
    --root_path $root_path_name \
    --data_path $data_path_name \
    --model_id $model_id_name'_'$seq_len'_'$pred_len \
    --model $model_name \
    --data $data_name \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --e_layers 1\
    --d_layers 4\
    --d_model 128 \
    --dropout 0.2\
    --head_dropout 0\
    --patch_len 16\
    --stride 8\
    --use_var_proj 0\
    --reduced_nvals 7\
    --des 'Exp' \
    --train_epochs 100\
    --patience 10\
    --lradj 'TST'\
    --pct_start 0.4 \
    --itr 1 \
    --batch_size 1024 \
    --learning_rate 0.0001 \
    --use_ps_loss "$use_ps_loss" \
    --ps_lambda "$ps_lambda" \
    --patch_len_threshold 24 \
    --alpha_init 0.5\
    >logs/bestall/$model_name'_'$model_id_name'_pl'$pred_len'_sl'$seq_len'_lambda'$ps_lambda.log