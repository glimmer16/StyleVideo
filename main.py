import os
from util import available_devices, format_devices
from omegaconf import OmegaConf
from train import main
from libs.stylemapper import Attentions, CrossAttention, FeedForward, TransformerBlock, GEGLU
import sys
sys.path.append('./libs')

CUDA_LAUNCH_BLOCKING=1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--control_type",
        type=str,
        default='canny',
        help="the type of control"
    )

    parser.add_argument(
        "--video_path",
        type=str,
        default='./data/video/car.mp4',
        help="the path to the input video"
    )

    parser.add_argument(
        "--style_img",
        type=str,
        default='./data/style_ref/VanGogh.png',
        help="the path to the style image"
    )

    parser.add_argument(
        "--ckpt_path",
        type=str,
        default='',
        help="the path to the embedding manager checkpoint"
    )

    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=12.0,
        help="the scale of classifier-free guidance"
    )

    parser.add_argument(
        "--source",
        type=str,
        default='a car',
        help="the prompt for source video"
    )

    parser.add_argument(
        "--out_root",
        type=str,
        default='outputs/',
        help="the path for saving"
    )

    parser.add_argument(
        "--max_step",
        type=int,
        default=300,
        help="the steps for training"
    )

    args = parser.parse_args()

    name = args.video_path.split('/')[-1]
    name = name.split('.')[0]
    config_root = "./configs/"
    config = os.path.join(config_root, f"{args.control_type}.yaml")
    para = OmegaConf.load(config)
    para.train_data.video_path = args.video_path
    para.style_img = args.style_img
    para.ckpt_path = args.ckpt_path
    para.guidance_scale = args.guidance_scale
    para.output_dir = os.path.join(args.out_root, f"{name}-{args.source}")
    para.train_data.prompt = args.source
    para.validation_data.prompts = [args.source]
    para.max_train_steps = args.max_step
    para.validation_steps = para.max_train_steps # the validation_steps are set to max_train_steps for saving time

    main(**para)
