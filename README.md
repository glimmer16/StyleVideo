# StyleVideo: One-shot Image-Guided Video Style Transfer

<h5 align="center"> 

[<img src="https://img.shields.io/badge/arXiv-Paper-red.svg?logo=arxiv">](https://arxiv.org/abs/2509.23760)
[![GitHub](https://img.shields.io/badge/GitHub-Code-green?logo=github)](https://github.com/glimmer16/StyleVideo)
[<img src="https://img.shields.io/badge/License-MIT-B762C1?logo=open-source-initiative&logoColor=white">](/LICENSE)

</div>

**This repository is the official PyTorch implementation of the paper "StyleVideo: One-shot Image-Guided Video Style Transfer".**

</div>

## 👀 Introduction

<img src="./assets//Pipeline.png" alt="StyleVideo" style="zoom:50%;" />

- We introduce StyleVideo, a novel **one-shot image-guided video style transfer framework** based on pretrained diffusion models, achieving the transfer of rich artistic details for the reference style.

- StyleVideo integrates **an inversion-based method** to learn the mapping from an image to a style-aware embedding, enabling the adoption of reference style. A **style loss** is further exploited to decouple the content and style.

- StyleVideo ensures the temporal coherence through the optimization of the **frame fusion attention**, as well as a frame interpolation to mitigate flickers.

## Main Results

<img src="./assets//StyleVideo.png" alt="StyleVideo" style="zoom:50%;" />

## Setup

### 1.Environment

```shell
git clone https://github.com/glimmer16/StyleVideo.git
conda env create -f environment.yaml
conda activate stylevideo
```

### 2. Download Pretrained Models

Download the [Stable Diffusion 1.5](https://huggingface.co/runwayml/stable-diffusion-v1-5/tree/main) and ControlNet 1.0 for [canny](https://huggingface.co/lllyasviel/sd-controlnet-canny/tree/main). 

Download the `flownet.pkl` weights from [RIFE](https://github.com/megvii-research/ECCV2022-RIFE).

Download the [clip-vit-14](https://huggingface.co/openai/clip-vit-large-patch14) and [vgg](https://github.com/naoto0804/pytorch-AdaIN/releases/tag/v0.0.0).

Put them in ```./models``` .

## Training of Style Inversion

```shell
bash style_inversion.sh
```

## Temporal Finetuning & Video Generation

After acquiring the image-specific style embedding, run the following command to generate style transfered videos:

```shell
bash generate.sh
```

## 🙏 Acknowledgement
This repo is mainly based on [controlvideo](https://github.com/thu-ml/controlvideo), [InST](https://github.com/zyxElsa/InST) and [ControlVideo](https://github.com/YBYBZhang/ControlVideo). Thanks to the original authors for their excellent work.


## 📝 Citation
Please cite our work if you use our code or discuss our findings in your own research:
```bibtex
@article{song2025unialignment,
  title={UniAlignment: Semantic Alignment for Unified Image Generation, Understanding, Manipulation and Perception},
  author={Song, Xinyang and Wang, Libin and Wang, Weining and Liu, Shaozhen and Zheng, Dandan and Chen, Jingdong and Li, Qi and Sun, Zhenan},
  journal={arXiv preprint arXiv:2509.23760},
  year={2025}
}
```
