"""
Unified pre-training / fine-tuning script (SimpleViTSeg, 14 bands, 96x96).
Default paths for fine-tuning:
    ./data/Hongshan_image.tif
    ./data/Hongshan_class.tif
    ./outputs/source_pretrained.pth
    ./outputs/finetune_best.pth
For source-domain pre-training, run with:
    python train_unified_finetune.py --mode pretrain --image ./data/Baoertu_image.tif --label ./data/Baoertu_class.tif --model_out ./outputs/source_pretrained.pth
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
    p.add_argument("--mode", choices=["pretrain", "finetune"], default="finetune")
    p.add_argument("--image", default="./data/Hongshan_image.tif")
    p.add_argument("--label", default="./data/Hongshan_class.tif")
    p.add_argument("--pretrained_weights", default="./outputs/source_pretrained.pth")
    p.add_argument("--model_out", default="./outputs/finetune_best.pth")
    p.add_argument("--label_ratio", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--patch_size", type=int, default=96)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--num_classes", type=int, default=5)
    p.add_argument("--ignore_index", type=int, default=255)
    p.add_argument("--in_chans", type=int, default=14)
    p.add_argument("--embed_dim", type=int, default=256)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--freeze_layers", type=int, default=3)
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

        all_patches = [(y, x) for y in range(0, self.h - patch + 1, stride)
                       for x in range(0, self.w - patch + 1, stride)]

        if label_ratio < 1.0:
            num_keep = max(int(len(all_patches) * label_ratio), 1)
            self.patches = random.sample(all_patches, num_keep)
        else:
            self.patches = all_patches

        print(f"Loading data: {len(self.patches)} patches | classes={num_c} | ratio={label_ratio}")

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

        if self.augment and random.random() > 0.5:
            img = np.flip(img, axis=2).copy()
            lbl = np.flip(lbl, axis=1).copy()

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
        x = torch.cat((self.vit.cls_token.expand(B, -1, -1), x), dim=1)
        x = self.vit.pos_drop(x + self.vit.pos_embed)
        for blk in self.vit.blocks:
            x = blk(x)
        x = self.vit.norm(x)[:, 1:, :]
        Hf, Wf = H // 16, W // 16
        logits = self.fc(x.permute(0, 2, 1).reshape(B, -1, Hf, Wf))
        return F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)


def train():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Mode: {args.mode}")
    print(f"Image: {args.image}")
    print(f"Label: {args.label}")
    print(f"Pretrained weights: {args.pretrained_weights}")
    print(f"Model output: {args.model_out}")

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)

    is_augment = (args.mode == "finetune")
    ds = DynamicRSDataset(
        args.image, args.label, args.stride, args.patch_size,
        args.ignore_index, args.num_classes, args.label_ratio,
        args.in_chans, augment=is_augment
    )
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    num_workers=args.num_workers, drop_last=True)

    model = SimpleViTSeg(
        num_classes=args.num_classes, in_chans=args.in_chans,
        embed_dim=args.embed_dim, depth=args.depth,
        img_size=args.patch_size
    ).to(device)

    if args.mode == "finetune" and args.pretrained_weights:
        if os.path.exists(args.pretrained_weights):
            print(f"Loading pre-trained weights: {args.pretrained_weights}")
            state = torch.load(args.pretrained_weights, map_location=device)
            model_dict = model.state_dict()
            filtered = {k: v for k, v in state.items()
                        if k in model_dict and model_dict[k].shape == v.shape}
            model_dict.update(filtered)
            model.load_state_dict(model_dict)
            print(f"Loaded {len(filtered)}/{len(state)} layers (mismatched head ignored)")
        else:
            print(f"Pretrained weights not found: {args.pretrained_weights}")

        for p in model.vit.patch_embed.parameters():
            p.requires_grad = False
        for i, blk in enumerate(model.vit.blocks):
            if i < args.freeze_layers:
                for p in blk.parameters():
                    p.requires_grad = False
        print(f"Frozen patch_embed and first {args.freeze_layers} Transformer blocks")

    actual_lr = 1e-3 if args.mode == "pretrain" else args.lr
    params = filter(lambda p: p.requires_grad, model.parameters())
    opt = optim.AdamW(params, lr=actual_lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=args.ignore_index)

    print(f"Start [{args.mode.upper()}] training | LR: {actual_lr}")

    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm.tqdm(dl, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for img, lbl in pbar:
            img, lbl = img.to(device), lbl.to(device)
            if (lbl != args.ignore_index).sum() == 0:
                continue

            opt.zero_grad()
            loss = loss_fn(model(img), lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            pbar.set_postfix(Loss=loss.item())

        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            torch.save(model.state_dict(), args.model_out)
            print(f"Model saved to: {args.model_out}")


if __name__ == "__main__":
    train()
