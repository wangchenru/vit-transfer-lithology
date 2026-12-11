# Vision Transformer Transfer Learning for Lithological Mapping

This repository contains the official PyTorch implementation, evaluation scripts, and environment configurations for the paper:
"A Transfer Learning-Based Vision Transformer Framework for Remote Sensing Lithological Mapping"

## 📖 Overview
This study proposes a Vision Transformer (ViT)-based transfer-learning framework. We investigate two strategies: Pre-training + Fine-tuning, and DANN.

## 📁 Code Structure
* `train_unified_baseline.py`: Baseline model training.
* `train_unified_finetune.py`: Fine-tuning model training.
* `dann_unified_backbone.py`: DANN model training.
* `eval_predict_model.py`: Evaluation and prediction.
* `plot_dann_curves_150.py`: Plotting curves.

## ⚙️ Environment Setup
To install dependencies, run:
pip install -r requirements.txt

## 🚀 Usage

### 1. Train Baseline Model
python train_unified_baseline.py --target_image "path/to/image.tif" --target_label "path/to/label.tif" --model_out "baseline_best.pth" --target_label_ratio 0.1 --epochs 150

### 2. Train Fine-tuning Model
python train_unified_finetune.py --mode pretrain --image "path/to/source.tif" --label "path/to/source_label.tif" --model_out "pretrained.pth" --epochs 150
python train_unified_finetune.py --mode finetune --image "path/to/target.tif" --label "path/to/target_label.tif" --pretrained_weights "pretrained.pth" --model_out "finetune_best.pth" --epochs 150

### 3. Train DANN Model
python dann_unified_backbone.py --source_image "path/to/source.tif" --source_label "path/to/source_label.tif" --target_image "path/to/target.tif" --target_label "path/to/target_label.tif" --model_out "dann_best.pth" --epochs 150

### 4. Evaluation and Prediction
python eval_predict_model.py --model "dann_best.pth" --image "path/to/target.tif" --label "path/to/target_label.tif" --arch simplevitseg --eval_mode full --save_tif "prediction_smoothed.tif"

### 5. Plot Training Curves
python plot_dann_curves_150.py

## 📊 Dataset
The study utilizes ASTER L1T multispectral imagery (14 bands) covering the Baoertu and Hongshan regions in Xinjiang, China.

## 📝 Citation
If you find this code or our research useful, please consider citing our paper.

## 📧 Contact
For any inquiries, please contact: ziyewang@cug.edu.cn
