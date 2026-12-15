# ViT-Lithology: A Vision Transformer-Based Transfer Learning Framework for Remote Sensing Lithological Mapping

This repository contains the Python implementation for cross-regional remote sensing lithological mapping using a lightweight Vision Transformer (ViT) backbone. Three modelling strategies are included:

1. **ViT baseline**: trains a ViT segmentation model using limited labelled samples from the target region.
2. **Pre-training and fine-tuning**: pre-trains on the source region and fine-tunes on limited labelled target samples.
3. **Domain-adversarial neural network (DANN)**: combines source supervision, limited target supervision, and adversarial domain adaptation.

The Baoertu district is used as the source region and the Hongshan district as the target region, both in Xinjiang, China.

## Repository Structure

```text
ViT-Lithology/
├── data/
│   ├── Baoertu_image.tif
│   ├── Baoertu_class.tif
│   ├── Hongshan_image.tif
│   └── Hongshan_class.tif
├── outputs/
├── train_unified_baseline.py
├── train_unified_finetune.py
├── dann_unified_backbone.py
├── eval_predict_model.py
├── requirements.txt
└── README.md
```

## Scripts

- `train_unified_baseline.py`: trains the target-region baseline model.
- `train_unified_finetune.py`: performs source-region pre-training (`--mode pretrain`) or target-region fine-tuning (`--mode finetune`).
- `dann_unified_backbone.py`: trains the unified-backbone DANN model.
- `eval_predict_model.py`: evaluates a trained model and saves metrics and prediction GeoTIFF.

## Data Format

Place the four raster files in `./data/`:

- `Baoertu_image.tif`: source-region ASTER 14-band image.
- `Baoertu_class.tif`: source-region single-band label raster, classes 1–8.
- `Hongshan_image.tif`: target-region ASTER 14-band image.
- `Hongshan_class.tif`: target-region single-band label raster, classes 1–5.

Label value `0` is treated as background/ignore (`ignore_index = 255`). Image and label rasters must share the same spatial extent, dimensions, and georeferencing.

## Environment

```bash
pip install -r requirements.txt
```

Recommended dependencies:

```text
torch>=1.10.0
timm>=0.6.0
rasterio>=1.2.0
numpy>=1.20.0
scipy>=1.7.0
tqdm>=4.62.0
pandas>=1.3.0
matplotlib>=3.4.0
```

CUDA is used automatically when available.

## Main Settings

- Input: 14 ASTER bands
- Patch size: 96 × 96
- Sliding-window stride: 8
- ViT patch size: 16 × 16
- Embedding dimension: 256
- Transformer depth: 6
- Attention heads: 8
- Target labelled-patch ratio: 10%
- DANN: batch size 4, epochs 150, lr 1e-4
- Adversarial weight: linear from 0 to 0.1 over 15 epochs starting at epoch 10

## Usage

Run commands from the repository root.

### 1. Train Baseline

```bash
python train_unified_baseline.py
```

Default output: `./outputs/baseline_best.pth`

### 2. Pre-training

```bash
python train_unified_finetune.py --mode pretrain
```

Default output: `./outputs/source_pretrained.pth`

### 3. Fine-tuning

```bash
python train_unified_finetune.py --mode finetune
```

Default output: `./outputs/finetune_best.pth`

The fine-tuning stage loads `./outputs/source_pretrained.pth`, ignores the mismatched 8-class classification head, and freezes the patch embedding layer and first three Transformer blocks.

### 4. Train DANN

```bash
python dann_unified_backbone.py
```

Default outputs:

- `./outputs/dann_unified_best.pth`
- `./outputs/dann_unified_best_history.csv`

### 5. Evaluation and Prediction

```bash
python eval_predict_model.py
```

Default outputs:

- Metrics: OA, Kappa, mIoU, Macro-F1
- Prediction GeoTIFF: `./outputs/Hongshan_dann_prediction.tif`

## Outputs

```text
outputs/baseline_best.pth
outputs/source_pretrained.pth
outputs/finetune_best.pth
outputs/dann_unified_best.pth
outputs/dann_unified_best_history.csv
outputs/Hongshan_dann_prediction.tif
```

## Contact

Corresponding author: ziyewang@cug.edu.cn
