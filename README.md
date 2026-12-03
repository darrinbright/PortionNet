# PortionNet: Distilling 3D Geometric Knowledge for Food Nutrition Estimation

[![Paper](https://img.shields.io/badge/Paper-JCVIS-blue.svg)](https://doi.org/10.15353/jcvis.v11i1.10005)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

Official PyTorch implementation of **PortionNet**, a novel cross-modal knowledge distillation framework for accurate food nutrition estimation from single RGB images.

> **PortionNet: Distilling 3D Geometric Knowledge for Food Nutrition Estimation**  
> Darrin Bright, Rakshith Raj, Kanchan Keisham  
> Vellore Institute of Technology  
> *Accepted at CVIS 2025 - 11th Annual Conference on Vision and Intelligent Systems*  
> *Journal of Computational Vision and Imaging Systems, 11(1), 28–32, 2026*

## Overview

PortionNet addresses the challenge of accurate food nutrition estimation from single RGB images by learning 3D geometric features from point clouds during training while requiring only RGB images at inference.

### Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="PortionNet Architecture" width="100%">
</p>

*Figure 1: Overview of the PortionNet framework. During training, the model uses both RGB images and point clouds with cross-modal knowledge distillation. At inference, only RGB images are required.*

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.0+ (for GPU training)

### Setup

```bash
git clone https://github.com/darrinbright/PortionNet.git
cd PortionNet

conda create -n portionnet python=3.8
conda activate portionnet

pip install -r requirements.txt
pip install open3d
```

## Dataset Preparation

### MetaFood3D

1. Request access to MetaFood3D through the [official Purdue University dataset website](https://lorenz.ecn.purdue.edu/~food3d/).
2. After obtaining access, organize your local preprocessed data as follows:

```
MetaFood3D/
├── Processed/Processed/Blender_render_images/
│   └── <Category>/<object_id>/<object_id>/Original/*.png
├── _MetaFood3D_new_Point_cloud/
│   └── _MetaFood3D_new_Point_cloud/Point_cloud/1024/
│       └── <Category>/<object_id>/*.ply
└── _MetaFood3D_new_complete_dataset_nutrition_v2.xlsx
```

Set `--data_dir` to the directory containing the RGB category folders and `--pointcloud_dir` to the directory containing the point-cloud category folders. Adjust the wrapper directories above to match your local extraction. The loader reads all images already present in `Original` folders; it does not extract or sample video frames.

Images are paired with nutrition records and point clouds using category and object ID. These correspond to the spreadsheet columns `Object_name` and `Food_Type`. All RGB views of one object share its nutrition record and point cloud. Missing or ambiguous pairings and invalid nutrition values raise errors for inspection.

RGB preprocessing consists of resizing to 224 × 224, tensor conversion, and ImageNet normalization. The loader applies no background removal or segmentation masks.

The split follows the notebooks' class-stratified 80/20 image-level procedure using the supplied seed. Views of the same object can occur in both partitions. Sorted image paths make new splits repeatable; exact historical notebook membership requires the original image lists. Training saves `split_seed<seed>.json` in `--output_dir`, and evaluation reuses this file. This workflow has no separate test partition.

### SimpleFood45

Download SimpleFood45 from [here](https://lorenz.ecn.purdue.edu/~gvinod/simplefood45/#:~:text=It%20contains%20images%20of%2045,%2C%20weight%2C%20and%20energy%20content) and use dataset-specific preprocessing for the fine-tuning workflow.

## Training

### Basic Training

```bash
python src/train.py \
  --data_dir /path/to/MetaFood3D/Processed/Processed/Blender_render_images \
  --pointcloud_dir /path/to/MetaFood3D/_MetaFood3D_new_Point_cloud/_MetaFood3D_new_Point_cloud/Point_cloud/1024 \
  --excel_path /path/to/MetaFood3D/_MetaFood3D_new_complete_dataset_nutrition_v2.xlsx \
  --output_dir ./outputs \
  --epochs 25 \
  --batch_size 16 \
  --seed 7
```

### Multi-Seed Training

For repeatable runs with different seeds:

```bash
# Seed 7
python src/train.py --data_dir /path/to/MetaFood3D/Processed/Processed/Blender_render_images --pointcloud_dir /path/to/MetaFood3D/_MetaFood3D_new_Point_cloud/_MetaFood3D_new_Point_cloud/Point_cloud/1024 --excel_path /path/to/MetaFood3D/_MetaFood3D_new_complete_dataset_nutrition_v2.xlsx --seed 7 --output_dir ./outputs/seed7

# Seed 13
python src/train.py --data_dir /path/to/MetaFood3D/Processed/Processed/Blender_render_images --pointcloud_dir /path/to/MetaFood3D/_MetaFood3D_new_Point_cloud/_MetaFood3D_new_Point_cloud/Point_cloud/1024 --excel_path /path/to/MetaFood3D/_MetaFood3D_new_complete_dataset_nutrition_v2.xlsx --seed 13 --output_dir ./outputs/seed13

# Seed 2023
python src/train.py --data_dir /path/to/MetaFood3D/Processed/Processed/Blender_render_images --pointcloud_dir /path/to/MetaFood3D/_MetaFood3D_new_Point_cloud/_MetaFood3D_new_Point_cloud/Point_cloud/1024 --excel_path /path/to/MetaFood3D/_MetaFood3D_new_complete_dataset_nutrition_v2.xlsx --seed 2023 --output_dir ./outputs/seed2023
```

### Key Hyperparameters

- `--rgb_only_ratio`: Proportion of batches trained in RGB-only mode (default: 0.3)
- `--lambda_distill`: Weight for distillation loss (default: 0.5)
- `--lambda_reg`: Weight for regression loss (default: 0.1)

## Evaluation

### Evaluate on MetaFood3D

Evaluate the validation partition saved during training.

```bash
# RGB-only mode (inference mode)
python src/evaluate.py \
  --data_dir /path/to/MetaFood3D/Processed/Processed/Blender_render_images \
  --pointcloud_dir /path/to/MetaFood3D/_MetaFood3D_new_Point_cloud/_MetaFood3D_new_Point_cloud/Point_cloud/1024 \
  --excel_path /path/to/MetaFood3D/_MetaFood3D_new_complete_dataset_nutrition_v2.xlsx \
  --checkpoint ./outputs/best_model_seed7.pt \
  --split_file ./outputs/split_seed7.json \
  --mode rgb_only \
  --output_file results_rgb.json

# Multimodal mode (with point clouds)
python src/evaluate.py \
  --data_dir /path/to/MetaFood3D/Processed/Processed/Blender_render_images \
  --pointcloud_dir /path/to/MetaFood3D/_MetaFood3D_new_Point_cloud/_MetaFood3D_new_Point_cloud/Point_cloud/1024 \
  --excel_path /path/to/MetaFood3D/_MetaFood3D_new_complete_dataset_nutrition_v2.xlsx \
  --checkpoint ./outputs/best_model_seed7.pt \
  --split_file ./outputs/split_seed7.json \
  --mode multimodal \
  --output_file results_multimodal.json
```

### Cross-Dataset Evaluation on SimpleFood45

SimpleFood45 requires its separate fine-tuning workflow and dataset-specific labels. The MetaFood3D loader and split files above do not implement this workflow; changing `--num_classes` alone does not make a MetaFood3D checkpoint compatible with SimpleFood45.

## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{bright2026portionnet,
  title={PortionNet: Distilling 3D Geometric Knowledge for Food Nutrition Estimation},
  author={Bright, Darrin and Raj, Rakshith and Keisham, Kanchan},
  journal={Journal of Computational Vision and Imaging Systems},
  volume={11},
  number={1},
  pages={28--32},
  year={2026},
  doi={10.15353/jcvis.v11i1.10005},
  url={https://openjournals.uwaterloo.ca/index.php/vsl/article/view/7120}
}
```

## Contact

- **Darrin Bright**: [darrin.bright2022@vitstudent.ac.in](mailto:darrin.bright2022@vitstudent.ac.in)
- **Rakshith Raj**: [rakshith.raj2022@vitstudent.ac.in](mailto:rakshith.raj2022@vitstudent.ac.in)
