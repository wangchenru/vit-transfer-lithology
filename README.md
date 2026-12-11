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
