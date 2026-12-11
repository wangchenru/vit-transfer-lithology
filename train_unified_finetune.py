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
    p.add_argument("--mode", choices=["pretrain", "finetune"], required=True, help="Mode: pretrain or finetune")
    p.add_argument("--image", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--pretrained_weights", default=None, help="Path to pre-trained weights for fine-tuning")
    p.add_argument("--model_out", required=True)
    p.add_argument("--label_ratio", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=150)  # <--- 已修改为 150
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
    def __init__(self, img_path, lbl_path, stride=8, patch=96, ignore=255, num_c=5, label_ratio=1.0, in_chans=14,
                 augment=False):
        self.img_path, self.lbl_path, self.stride, self.patch = img_path, lbl_path, stride, patch
        self.ignore, self.num_c, self.augment = ignore, num_c, augment

        with rasterio.open(img_path) as src:
            self.w, self.h = src.width, src.height
            full_img = src.read().astype(np.float32)
            self.mean = full_img.mean(axis=(1, 2), keepdims=True)
            self.std = full_img.std(axis=(1, 2), keepdims=True) + 1e-6
            del full_img

        self.use_bands = list(range(1, min(in_chans, src.count) + 1))
        self.mean = self.mean[[b - 1 for b in self.use_bands]]
        self.std = self.std[[b - 1 for b in self.use_bands]]

        all_patches = [(y, x) for y in range(0, self.h - patch + 1, stride) for x in
                       range(0, self.w - patch + 1, stride)]

        if label_ratio < 1.0:
            num_keep = max(int(len(all_patches) * label_ratio), 1)
            self.patches = random.sample(all_patches, num_keep)
        else:
            self.patches = all_patches

        print(f"Loading data: Total patches {len(self.patches)} | Classes: {num_c} | Label ratio: {label_ratio}")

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

    is_augment = (args.mode == "finetune")

    ds = DynamicRSDataset(
        args.image, args.label, args.stride, args.patch_size,
        args.ignore_index, args.num_classes, args.label_ratio, args.in_chans,
        augment=is_augment
    )
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers, drop_last=True)

    model = SimpleViTSeg(
        num_classes=args.num_classes, in_chans=args.in_chans,
        embed_dim=args.embed_dim, depth=args.depth, img_size=args.patch_size
    ).to(device)

    # ================= Core logic for loading pre-trained weights =================
    if args.mode == "finetune" and args.pretrained_weights:
        print(f"==> Loading source domain pre-trained weights: {args.pretrained_weights}")
        state = torch.load(args.pretrained_weights, map_location=device)

        model_dict = model.state_dict()
        # Filter out mismatched layers (e.g., the 8-class fc layer) and keep the backbone
        filtered_state = {k: v for k, v in state.items() if k in model_dict and model_dict[k].shape == v.shape}

        model_dict.update(filtered_state)
        model.load_state_dict(model_dict)
        print(f"Successfully loaded {len(filtered_state)} / {len(state)} parameter layers (Mismatched 8-class head ignored)")
    # ==============================================================================

    actual_lr = args.lr if args.mode == "finetune" else 1e-3
    opt = optim.AdamW(model.parameters(), lr=actual_lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=args.ignore_index)

    print(f"========== Start [{args.mode.upper()}] training ==========")
    print(f"Device: {device} | Learning rate: {actual_lr}")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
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

            total_loss += loss.item()
            pbar.set_postfix(Loss=loss.item())

        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            torch.save(model.state_dict(), args.model_out)
            print(f"  -> Model saved to: {args.model_out}")


if __name__ == "__main__":
    train()
