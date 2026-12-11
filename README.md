markdown
# Vision Transformer Transfer Learning for Lithological Mapping

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)](https://pytorch.org/)

This repository contains the official PyTorch implementation, evaluation scripts, and environment configurations for the paper:
**"A Transfer Learning-Based Vision Transformer Framework for Remote Sensing Lithological Mapping"**

## 📖 Overview
This study proposes a Vision Transformer (ViT)-based transfer-learning framework for cross-regional remote sensing lithological mapping. We investigate two knowledge-transfer strategies:
1. **Pre-training + Fine-tuning**: Pre-train on the source region (Baoertu) and fine-tune on limited labels (10%) in the target region (Hongshan).
2. **DANN (Domain-Adversarial Neural Network)**: Align source and target distributions using a Gradient Reversal Layer (GRL) and unlabeled target data.

To ensure absolute fairness, all models (Baseline, Fine-tuning, and DANN) are built upon a unified backbone: **ViT (6 layers, 256-dim, 14 ASTER bands, 96×96 patches)**.

## 📁 Code Structure
*   `train_unified_baseline.py`: Training pipeline for the supervised Baseline model from scratch.
*   `train_unified_finetune.py`: Training pipeline for the Pre-training + Fine-tuning model. (Includes logic to filter out mismatched classification heads).
*   `dann_unified_backbone.py`: Training pipeline for the Domain-Adversarial Neural Network (DANN).
*   `eval_predict_model.py`: Unified evaluation script for calculating metrics (OA, Kappa, mIoU, Macro-F1) and generating smoothed prediction GeoTIFFs.
*   `plot_dann_curves_150.py`: Script for generating the training loss and accuracy curves (Figure 12 in the paper).

## ⚙️ Environment Setup
We recommend using a Conda environment with Python 3.8+. To install the necessary dependencies, run:
```bash
pip install -r requirements.txt
(Dependencies include: torch, timm, rasterio, numpy, scipy, matplotlib, pandas, tqdm)

🚀 Usage
1. Train Baseline Model
bash
python train_unified_baseline.py --target_image "path/to/image.tif" --target_label "path/to/label.tif" --model_out "baseline_best.pth" --target_label_ratio 0.1 --epochs 60
2. Train Fine-tuning Model
First, pre-train the model on the source domain, then fine-tune on the target domain:

bash
# Step 1: Pretrain
python train_unified_finetune.py --mode pretrain --image "path/to/source.tif" --label "path/to/source_label.tif" --model_out "pretrained.pth" --epochs 40

# Step 2: Finetune
python train_unified_finetune.py --mode finetune --image "path/to/target.tif" --label "path/to/target_label.tif" --pretrained_weights "pretrained.pth" --model_out "finetune_best.pth" --epochs 60
3. Train DANN Model
bash
python dann_unified_backbone.py --source_image "path/to/source.tif" --source_label "path/to/source_label.tif" --target_image "path/to/target.tif" --target_label "path/to/target_label.tif" --model_out "dann_best.pth" --epochs 60
4. Evaluation and Prediction
Calculate metrics and save the smoothed prediction map (.tif):

bash
python eval_predict_model.py --model "dann_best.pth" --image "path/to/target.tif" --label "path/to/target_label.tif" --arch simplevitseg --eval_mode full --save_tif "prediction_smoothed.tif"
5. Plot Training Curves
bash
python plot_dann_curves_150.py
📊 Dataset
The study utilizes ASTER L1T multispectral imagery (14 bands) covering the Baoertu (source) and Hongshan (target) regions in Xinjiang, China. The data preprocessing steps (radiometric calibration, FLAASH atmospheric correction) and label harmonization details are fully described in the manuscript.

📝 Citation
If you find this code or our research useful in your work, please consider citing our paper:

bibtex
@article{wang2025vitlithology,
  title={A Transfer Learning-Based Vision Transformer Framework for Remote Sensing Lithological Mapping},
  author={Wang, Chenru and Wang, Ziye},
  journal={[Journal Name]},
  year={2025}
}
📧 Contact
For any questions or inquiries regarding the code or the paper, please contact the corresponding author: [ziyewang@cug.edu.cn]
