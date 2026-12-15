import os
import subprocess

# ==========================================
# One-Click Execution Script
# Place the ASTER .tif files in the './data' folder before running.
# ==========================================

DATA_DIR = "./data"
OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Input and output paths (modify filenames if necessary)
SOURCE_IMG = os.path.join(DATA_DIR, "Baoertu_image.tif")
SOURCE_LBL = os.path.join(DATA_DIR, "Baoertu_class.tif")
TARGET_IMG = os.path.join(DATA_DIR, "Hongshan_image.tif")
TARGET_LBL = os.path.join(DATA_DIR, "Hongshan_class.tif")

BASELINE_MODEL = os.path.join(OUT_DIR, "baseline_best.pth")
PRETRAIN_MODEL = os.path.join(OUT_DIR, "source_pretrained.pth")
FINETUNE_MODEL = os.path.join(OUT_DIR, "finetune_best.pth")
DANN_MODEL = os.path.join(OUT_DIR, "dann_best.pth")
PRED_TIF = os.path.join(OUT_DIR, "dann_prediction_smoothed.tif")


def run_command(cmd):
    print("=" * 60)
    print("Running:", cmd)
    print("=" * 60)
    subprocess.run(cmd, shell=True, check=True)


if __name__ == "__main__":
    print("\n[Step 1/5] Training Baseline Model...")
    run_command(
        f'python train_unified_baseline.py '
        f'--target_image "{TARGET_IMG}" --target_label "{TARGET_LBL}" '
        f'--model_out "{BASELINE_MODEL}" --target_label_ratio 0.1 --epochs 150'
    )

    print("\n[Step 2/5] Pre-training on Source Domain...")
    run_command(
        f'python train_unified_finetune.py --mode pretrain '
        f'--image "{SOURCE_IMG}" --label "{SOURCE_LBL}" '
        f'--model_out "{PRETRAIN_MODEL}" --num_classes 8 --epochs 150'
    )

    print("\n[Step 3/5] Fine-tuning on Target Domain...")
    run_command(
        f'python train_unified_finetune.py --mode finetune '
        f'--image "{TARGET_IMG}" --label "{TARGET_LBL}" '
        f'--pretrained_weights "{PRETRAIN_MODEL}" '
        f'--model_out "{FINETUNE_MODEL}" --num_classes 5 --label_ratio 0.1 --epochs 150'
    )

    print("\n[Step 4/5] Training DANN Model...")
    run_command(
        f'python dann_unified_backbone.py '
        f'--source_image "{SOURCE_IMG}" --source_label "{SOURCE_LBL}" '
        f'--target_image "{TARGET_IMG}" --target_label "{TARGET_LBL}" '
        f'--model_out "{DANN_MODEL}" --epochs 150'
    )

    print("\n[Step 5/5] Evaluating DANN and Saving Smoothed Map...")
    run_command(
        f'python eval_predict_model.py '
        f'--model "{DANN_MODEL}" --image "{TARGET_IMG}" --label "{TARGET_LBL}" '
        f'--arch simplevitseg --eval_mode full --save_tif "{PRED_TIF}"'
    )

    print("\n[Optional] Generating training curves...")
    run_command("python plot_dann_curves_150.py")

    print("\nAll processes completed successfully. Check the outputs folder.")
