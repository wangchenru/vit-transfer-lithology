"""
Unified evaluation and prediction script.
Default input paths:
    ./outputs/dann_unified_best.pth
    ./data/Hongshan_image.tif
    ./data/Hongshan_class.tif
Default output path:
    ./outputs/Hongshan_dann_prediction.tif
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import rasterio
from rasterio.windows import Window
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from scipy import ndimage


def get_args():
    parser = argparse.ArgumentParser(description="Unified evaluation for lithology segmentation")
    parser.add_argument("--model", default="./outputs/dann_unified_best.pth")
    parser.add_argument("--image", default="./data/Hongshan_image.tif")
    parser.add_argument("--label", default="./data/Hongshan_class.tif")
    parser.add_argument("--arch", default="simplevitseg", choices=["vitlithology", "simplevitseg"])
    parser.add_argument("--eval_mode", default="full", choices=["full", "right_half", "right_25pct"])
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--in_chans", type=int, default=14)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--patch_size", type=int, default=96)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--ignore_index", type=int, default=255)
    parser.add_argument("--save_tif", default="./outputs/Hongshan_dann_prediction.tif")
    return parser.parse_args()


class ViTLithology(nn.Module):
    def __init__(self, num_classes=5, in_chans=14, embed_dim=256, depth=6, num_heads=8, img_size=96):
        super().__init__()
        from timm.models.vision_transformer import VisionTransformer
        self.vit = VisionTransformer(
            img_size=img_size, patch_size=16, in_chans=in_chans,
            embed_dim=embed_dim, depth=depth, num_heads=num_heads, num_classes=0
        )
        self.fc = nn.Conv2d(embed_dim, num_classes, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.vit.patch_embed(x)
        cls = self.vit.cls_token.expand(B, -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = self.vit.pos_drop(x + self.vit.pos_embed)
        for blk in self.vit.blocks:
            x = blk(x)
        x = self.vit.norm(x)[:, 1:, :]
        Hf, Wf = H // 16, W // 16
        feat = x.permute(0, 2, 1).reshape(B, -1, Hf, Wf)
        logits = self.fc(feat)
        return F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)


class SimpleViTSeg(nn.Module):
    def __init__(self, num_classes=5, in_chans=14, embed_dim=256, depth=6, num_heads=8, img_size=96):
        super().__init__()
        from timm.models.vision_transformer import VisionTransformer
        self.vit = VisionTransformer(
            img_size=img_size, patch_size=16, in_chans=in_chans,
            embed_dim=embed_dim, depth=depth, num_heads=num_heads, num_classes=0
        )
        self.fc = nn.Conv2d(embed_dim, num_classes, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.vit.patch_embed(x)
        cls = self.vit.cls_token.expand(B, -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = self.vit.pos_drop(x + self.vit.pos_embed)
        for blk in self.vit.blocks:
            x = blk(x)
        x = self.vit.norm(x)[:, 1:, :]
        Hf, Wf = H // 16, W // 16
        feat = x.permute(0, 2, 1).reshape(B, -1, Hf, Wf)
        logits = self.fc(feat)
        return F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)


def build_model(args):
    if args.arch == "vitlithology":
        return ViTLithology(num_classes=args.num_classes, in_chans=args.in_chans,
                            embed_dim=args.embed_dim, depth=args.depth,
                            num_heads=args.num_heads, img_size=args.patch_size)
    elif args.arch == "simplevitseg":
        return SimpleViTSeg(num_classes=args.num_classes, in_chans=args.in_chans,
                            embed_dim=args.embed_dim, depth=args.depth,
                            num_heads=args.num_heads, img_size=args.patch_size)
    raise ValueError(args.arch)


class EvalDataset(Dataset):
    def __init__(self, img_path, lbl_path, patch=96, stride=8, eval_mode="full", num_c=5, ignore=255, in_chans=14):
        self.img_path = img_path
        self.lbl_path = lbl_path
        self.patch = patch
        self.stride = stride
        self.eval_mode = eval_mode
        self.num_c = num_c
        self.ignore = ignore

        with rasterio.open(img_path) as src:
            self.w = src.width
            self.h = src.height
            self.bands = src.count
            full_img = src.read().astype(np.float32)
            self.mean = full_img.mean(axis=(1, 2), keepdims=True)
            self.std = full_img.std(axis=(1, 2), keepdims=True) + 1e-6
            del full_img

        self.use_bands = list(range(1, min(in_chans, self.bands) + 1))
        band_idx = [b - 1 for b in self.use_bands]
        self.mean = self.mean[band_idx]
        self.std = self.std[band_idx]

        if eval_mode == "right_half":
            test_start_x = int(self.w * 0.5)
        elif eval_mode == "right_25pct":
            test_start_x = int(self.w * 0.75)
        else:
            test_start_x = 0

        self.patches = []
        for y in range(0, self.h - patch + 1, stride):
            for x in range(0, self.w - patch + 1, stride):
                if eval_mode != "full" and x < test_start_x:
                    continue
                self.patches.append((y, x))

        print(f"[eval_mode={eval_mode}] test_start_x={test_start_x} | patches={len(self.patches)}")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        y, x = self.patches[idx]
        with rasterio.open(self.img_path) as src:
            win = Window(x, y, self.patch, self.patch)
            img = src.read(self.use_bands, window=win).astype(np.float32)
            img = (img - self.mean) / self.std
        with rasterio.open(self.lbl_path) as src:
            lbl = src.read(1, window=win).astype(np.int64)
        lbl[lbl == 0] = self.ignore
        lbl = lbl - 1
        lbl[(lbl < 0) | (lbl >= self.num_c)] = self.ignore
        return (torch.from_numpy(img).float(), torch.from_numpy(lbl).long(),
                torch.tensor([y, x], dtype=torch.long))


def compute_metrics(confusion):
    C = confusion.shape[0]
    total = confusion.sum()
    correct = np.trace(confusion)
    oa = correct / total if total > 0 else 0.0
    row_sum = confusion.sum(axis=1)
    col_sum = confusion.sum(axis=0)
    pe = (row_sum * col_sum).sum() / (total * total) if total > 0 else 0.0
    kappa = (oa - pe) / (1.0 - pe) if (1.0 - pe) > 0 else 0.0
    ious, f1s = [], []
    for c in range(C):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        ious.append(tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0)
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return {"OA": float(oa), "Kappa": float(kappa),
            "mIoU": float(np.mean(ious)), "Macro-F1": float(np.mean(f1s))}


@torch.no_grad()
def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | arch: {args.arch} | eval_mode: {args.eval_mode}")
    print(f"Model: {args.model}")
    print(f"Image: {args.image}")
    print(f"Label: {args.label}")
    print(f"Save tif: {args.save_tif}")

    model = build_model(args).to(device)
    state = torch.load(args.model, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    dataset = EvalDataset(args.image, args.label, patch=args.patch_size, stride=args.stride,
                          eval_mode=args.eval_mode, num_c=args.num_classes,
                          ignore=args.ignore_index, in_chans=args.in_chans)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    confusion = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
    pred_full = np.zeros((dataset.h, dataset.w), dtype=np.uint8) if args.save_tif else None

    for img, lbl, coords in loader:
        img = img.to(device)
        logits = model(img)
        pred = logits.argmax(dim=1).cpu().numpy()
        lbl_np = lbl.numpy()

        for b in range(pred.shape[0]):
            p = pred[b].ravel()
            g = lbl_np[b].ravel()
            mask = (g != args.ignore_index)
            idx = g[mask] * args.num_classes + p[mask]
            counts = np.bincount(idx, minlength=args.num_classes * args.num_classes)
            confusion += counts.reshape(args.num_classes, args.num_classes)

        if pred_full is not None:
            for b in range(pred.shape[0]):
                y, x = int(coords[b, 0]), int(coords[b, 1])
                center_y = y + args.patch_size // 2
                center_x = x + args.patch_size // 2
                half_s = args.stride // 2

                y_start = max(0, center_y - half_s)
                y_end = min(dataset.h, center_y + half_s)
                x_start = max(0, center_x - half_s)
                x_end = min(dataset.w, center_x + half_s)

                py_start = y_start - y
                py_end = y_end - y
                px_start = x_start - x
                px_end = x_end - x

                if y_end > y_start and x_end > x_start:
                    pred_full[y_start:y_end, x_start:x_end] = pred[b][py_start:py_end, px_start:px_end].astype(np.uint8) + 1

    metrics = compute_metrics(confusion)
    print("=" * 60)
    print(f"Overall Accuracy (OA): {metrics['OA']:.4f}")
    print(f"Kappa: {metrics['Kappa']:.4f}")
    print(f"mIoU: {metrics['mIoU']:.4f}")
    print(f"Macro-F1: {metrics['Macro-F1']:.4f}")
    print("=" * 60)

    if args.save_tif and pred_full is not None:
        print("Applying 3x3 mode filter for smoothing...")

        def mode_filter(window):
            counts = np.bincount(window.astype(int).ravel())
            return np.argmax(counts)

        pred_full_smoothed = ndimage.generic_filter(pred_full, mode_filter, size=3)

        os.makedirs(os.path.dirname(args.save_tif) or ".", exist_ok=True)

        with rasterio.open(args.image) as src:
            profile = src.profile.copy()
        profile.update(count=1, dtype=rasterio.uint8, nodata=0)
        with rasterio.open(args.save_tif, "w", **profile) as dst:
            dst.write(pred_full_smoothed.astype(np.uint8), 1)
        print(f"Smoothed classification map saved to: {args.save_tif}")


if __name__ == "__main__":
    main()
