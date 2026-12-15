"""
Unified baseline training script (SimpleViTSeg, 14 bands, 96x96).
Default input paths:
    ./data/Hongshan_image.tif
    ./data/Hongshan_class.tif
Default output path:
    ./outputs/baseline_best.pth
"""

import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import rasterio
from rasterio.windows import Window
import tqdm


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target_image", default="./data/Hongshan_image.tif")
    p.add_argument("--target_label", default="./data/Hongshan_class.tif")
    p.add_argument("--model_out", default="./outputs/baseline_best.pth")
    p.add_argument("--target_label_ratio", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--patch_size", type=int, default=96)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num_classes", type=int, default=5)
    p.add_argument("--ignore_index", type=int, default=255)
    p.add_argument("--in_chans", type=int, default=14)
    p.add_argument("--embed_dim", type=int, default=256)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


class DynamicRSDataset(Dataset):
    def __init__(self, img_path, lbl_path, stride=8, patch=96, ignore=255,
                 num_c=5, label_ratio=1.0, in_chans=14, augment=False):
        self.img_path = img_path
        self.lbl_path = lbl_path
        self.stride = stride
        self.patch = patch
        self.ignore = ignore
        self.num_c = num_c
        self.augment = augment

        with rasterio.open(img_path) as src:
            self.w = src.width
            self.h = src.height
            full_img = src.read().astype(np.float32)
            self.mean = full_img.mean(axis=(1, 2), keepdims=True)
            self.std = full_img.std(axis=(1, 2), keepdims=True) + 1e-6
            del full_img

        self.use_bands = list(range(1, min(in_chans, src.count) + 1))
        self.mean = self.mean[[b - 1 for b in self.use_bands]]
        self.std = self.std[[b - 1 for b in self.use_bands]]

        all_patches = []
        for y in range(0, self.h - patch + 1, stride):
            for x in range(0, self.w - patch + 1, stride):
                all_patches.append((y, x))

        if label_ratio < 1.0:
            num_keep = max(int(len(all_patches) * label_ratio), 1)
            self.patches = random.sample(all_patches, num_keep)
        else:
            self.patches = all_patches
        print(f"Dataset patches: {len(self.patches)} (ratio {label_ratio})")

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

        if self.augment:
            if random.random() > 0.5:
                img = np.flip(img, axis=2).copy()
                lbl = np.flip(lbl, axis=1).copy()
            if random.random() > 0.5:
                img = np.flip(img, axis=1).copy()
                lbl = np.flip(lbl, axis=0).copy()

        return torch.from_numpy(img).float(), torch.from_numpy(lbl).long()


class SimpleViTSeg(nn.Module):
    def __init__(self, num_classes=5, in_chans=14, embed_dim=256, depth=6, img_size=96):
        super().__init__()
        from timm.models.vision_transformer import VisionTransformer
        self.vit = VisionTransformer(
            img_size=img_size, patch_size=16, in_chans=in_chans,
            embed_dim=embed_dim, depth=depth, num_heads=8, num_classes=0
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


def train():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Target image: {args.target_image}")
    print(f"Target label: {args.target_label}")
    print(f"Model output: {args.model_out}")

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)

    train_ds = DynamicRSDataset(args.target_image, args.target_label,
                                args.stride, args.patch_size, args.ignore_index,
                                args.num_classes, args.target_label_ratio,
                                args.in_chans, augment=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.num_workers, drop_last=True)

    model = SimpleViTSeg(num_classes=args.num_classes, in_chans=args.in_chans,
                         embed_dim=args.embed_dim, depth=args.depth,
                         img_size=args.patch_size).to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=args.ignore_index)

    print("Start training unified baseline (SimpleViTSeg, patch_size=16)")
    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm.tqdm(train_dl, desc=f"Epoch {epoch + 1}")
        for img, lbl in pbar:
            img, lbl = img.to(device), lbl.to(device)
            if (lbl != args.ignore_index).sum() == 0:
                continue

            opt.zero_grad()
            out = torch.clamp(model(img), -10, 10)
            loss = loss_fn(out, lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            pbar.set_postfix(Loss=loss.item())

        torch.save(model.state_dict(), args.model_out)

    print(f"Baseline training complete, weights saved to: {args.model_out}")


if __name__ == "__main__":
    train()
