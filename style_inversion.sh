CUDA_VISIBLE_DEVICES=0

python libs/style_inversion.py \
    --train_data_dir data/style_ref/VanGogh.png \
    --max_train_steps 3000 \
    --scale_lr \
    --output_dir results/style_inversion/VanGogh