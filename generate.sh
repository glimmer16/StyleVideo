CUDA_VISIBLE_DEVICES=1 

python main.py \
    --video_path data/video/car.mp4 \
    --style_img data/style_ref/VanGogh.png \
    --ckpt_path results/style_inversion/VanGogh/learned_embeds.pt \
    --guidance_scale 8.0 \
    --source "a car" \
    --out_root results/output/car_vangogh