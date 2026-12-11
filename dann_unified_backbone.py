"""
DANN with unified backbone (ViT-Lithology: 6 layers, 256-dim, 14 bands, 96x96)
- Z-score normalization (consistent with pre-training/fine-tuning)
- Faster training: larger batch, num_workers, per-epoch batch limit
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import rasterio
from rasterio.windows import Window
import tqdm
import pandas as pd
import random
import gc

# ---------------------------- Arguments ----------------------------
def get_args():
    parser = argparse.ArgumentParser(description="DANN unified backbone (fixed normalization, faster)")
    parser.add_argument("--source_image", required=True)
    parser.add_argument("--source_label", required=True)
    parser.add_argument("--target_image", required=True)
    parser.add_argument("--target_label", required=True)
    parser.add_argument("--pretrained", default=None)
    parser.add_argument("--model_out", default="dann_unified_best.pth")
    parser.add_argument("--target_label_ratio", type=float, default=0.1)
    parser.add_argument("--adv_start_epoch", type=int, default=10)
    parser.add_argument("--lambda_adv_max", type=float, default=0.1)
    parser.add_argument("--adv_ramp_epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=150)  # <--- 已修改为 150
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--patch_size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--clip_grad", type=float, default=1.0)
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--ignore_index", type=int, default=255)
    parser.add_argument("--target_sup_weight", type=float, default=1.0)
    parser.add_argument("--feature_level_adv", action="store_true", default=True)
    parser.add_argument("--in_chans", type=int, default=14)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--max_batches_per_epoch", type=int, default=2000,
                        help="Max batches per epoch, 0 means no limit")
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()

# ---------------------------- Gradient Reversal Layer ----------------------------
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

def grad_reverse(x, alpha):
    return GradReverse.apply(x, alpha)

# ---------------------------- Dynamic Dataset (Z-score Normalization) ----------------------------
class DynamicRSDataset(Dataset):
    def __init__(self, img_path, lbl_path=None, stride=8, patch=96,
                 augment=False, ignore=255, num_c=5, label_ratio=1.0,
                 in_chans=14):
        self.img_path = img_path
        self.lbl_path = lbl_path
        self.stride = stride
        self.patch = patch
        self.augment = augment
        self.ignore = ignore
        self.num_c = num_c
        self.has_lbl = lbl_path is not None

        with rasterio.open(img_path) as src:
            self.w = src.width
            self.h = src.height
            self.bands = src.count
            # Read the full image to compute Z-score parameters (consistent with fine-tuning)
            full_img = src.read().astype(np.float32)
            self.mean = full_img.mean(axis=(1, 2), keepdims=True)
            self.std = full_img.std(axis=(1, 2), keepdims=True) + 1e-6
            del full_img

        self.use_bands = list(range(1, min(in_chans, self.bands) + 1))
        # Keep only the mean/std for the used bands
        self.mean = self.mean[self.use_bands[0]-1:self.use_bands[-1]]
        self.std = self.std[self.use_bands[0]-1:self.use_bands[-1]]

        all_patches = []
        for y in range(0, self.h - patch + 1, stride):
            for x in range(0, self.w - patch + 1, stride):
                all_patches.append((y, x))

        if self.has_lbl and label_ratio < 1.0:
            num_keep = int(len(all_patches) * label_ratio)
            indices = np.random.choice(len(all_patches), num_keep, replace=False)
            self.patches = [all_patches[i] for i in indices]
        else:
            self.patches = all_patches

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        y, x = self.patches[idx]
        with rasterio.open(self.img_path) as src:
            win = Window(x, y, self.patch, self.patch)
            img = src.read(self.use_bands, window=win).astype(np.float32)
            img = (img - self.mean) / self.std   # Z-score normalization

        if self.has_lbl:
            with rasterio.open(self.lbl_path) as src:
                lbl = src.read(1, window=win).astype(np.int64)
            lbl[lbl == 0] = self.ignore
            lbl = lbl - 1
            lbl[(lbl < 0) | (lbl >= self.num_c)] = self.ignore
        else:
            lbl = np.full((self.patch, self.patch), self.ignore, dtype=np.int64)

        if self.augment:
            if random.random() > 0.5:
                img = np.flip(img, axis=2).copy()
                if self.has_lbl: lbl = np.flip(lbl, axis=1).copy()
            if random.random() > 0.5:
                img = np.flip(img, axis=1).copy()
                if self.has_lbl: lbl = np.flip(lbl, axis=0).copy()

        return torch.from_numpy(img).float(), torch.from_numpy(lbl).long()

# ---------------------------- Segmentation Network ----------------------------
class SimpleViTSeg(nn.Module):
    def __init__(self, num_classes=5, in_chans=14, embed_dim=256, depth=6, img_size=96):
        super().__init__()
        from timm.models.vision_transformer import VisionTransformer
        self.vit = VisionTransformer(
            img_size=img_size, patch_size=16, in_chans=in_chans,
            embed_dim=embed_dim, depth=depth, num_heads=8, num_classes=0
        )
        self.fc = nn.Conv2d(embed_dim, num_classes, 1)

    def forward(self, x, return_feat=False):
        B, C, H, W = x.shape
        x = self.vit.patch_embed(x)
        cls = self.vit.cls_token.expand(B, -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = self.vit.pos_drop(x + self.vit.pos_embed)
        for blk in self.vit.blocks:
            x = blk(x)
        x = self.vit.norm(x)
        x = x[:, 1:, :]
        Hf, Wf = H // 16, W // 16
        feat = x.permute(0, 2, 1).reshape(B, -1, Hf, Wf)
        logits = self.fc(feat)
        logits = F.interpolate(logits, size=(H, W), mode='bilinear')
        if return_feat:
            return logits, feat
        return logits

# ---------------------------- Discriminator (GAP scheme) ----------------------------
class Discriminator(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 128, kernel_size=3, stride=1, padding=1)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x = self.lrelu(self.conv1(x))
        x = self.gap(x)
        x = x.reshape(x.size(0), -1)
        x = self.fc(x)
        return torch.sigmoid(x)

# ---------------------------- Trainer ----------------------------
class SemiDANN:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {self.device}")

        self.source_dataset = DynamicRSDataset(
            args.source_image, args.source_label, stride=args.stride, patch=args.patch_size,
            augment=args.augment, ignore=args.ignore_index, num_c=args.num_classes,
            label_ratio=1.0, in_chans=args.in_chans
        )
        self.target_labeled_dataset = DynamicRSDataset(
            args.target_image, args.target_label, stride=args.stride, patch=args.patch_size,
            augment=args.augment, ignore=args.ignore_index, num_c=args.num_classes,
            label_ratio=args.target_label_ratio, in_chans=args.in_chans
        )
        self.target_unlabeled_dataset = DynamicRSDataset(
            args.target_image, lbl_path=None, stride=args.stride, patch=args.patch_size,
            augment=args.augment, ignore=args.ignore_index, num_c=args.num_classes,
            label_ratio=1.0, in_chans=args.in_chans
        )

        print(f"Source domain patches: {len(self.source_dataset)}")
        print(f"Target labeled patches: {len(self.target_labeled_dataset)} (ratio {args.target_label_ratio})")
        print(f"Target unlabeled patches: {len(self.target_unlabeled_dataset)}")

        self.src_loader = DataLoader(self.source_dataset, batch_size=args.batch, shuffle=True,
                                     num_workers=args.num_workers, pin_memory=True, drop_last=True)
        self.tgt_label_loader = DataLoader(self.target_labeled_dataset, batch_size=args.batch, shuffle=True,
                                           num_workers=args.num_workers, pin_memory=True, drop_last=True)
        self.tgt_unlabel_loader = DataLoader(self.target_unlabeled_dataset, batch_size=args.batch, shuffle=True,
                                             num_workers=args.num_workers, pin_memory=True, drop_last=True)

        self.seg = SimpleViTSeg(
            num_classes=args.num_classes,
            in_chans=args.in_chans,
            embed_dim=args.embed_dim,
            depth=args.depth,
            img_size=args.patch_size
        ).to(self.device)

        if args.pretrained and os.path.exists(args.pretrained):
            print(f"Loading pretrained model: {args.pretrained}")
            state = torch.load(args.pretrained, map_location=self.device)
            self.seg.load_state_dict(state, strict=False)

        disc_in_channels = args.embed_dim if args.feature_level_adv else args.num_classes
        self.disc = Discriminator(in_channels=disc_in_channels).to(self.device)

        self.seg_loss_fn = nn.CrossEntropyLoss(ignore_index=args.ignore_index)
        self.domain_loss_fn = nn.BCELoss()

        self.opt_seg = optim.AdamW(self.seg.parameters(), lr=args.lr, weight_decay=1e-4)
        self.opt_disc = optim.AdamW(self.disc.parameters(), lr=args.lr * 0.1, weight_decay=1e-4)

        total_steps = args.epochs * min(len(self.src_loader), len(self.tgt_unlabel_loader))
        warmup_steps = args.warmup_epochs * min(len(self.src_loader), len(self.tgt_unlabel_loader))
        s1 = optim.lr_scheduler.LinearLR(self.opt_seg, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps)
        s2 = optim.lr_scheduler.CosineAnnealingLR(self.opt_seg, T_max=total_steps - warmup_steps)
        self.sched_seg = optim.lr_scheduler.SequentialLR(self.opt_seg, [s1, s2], [warmup_steps])

        self.history = {"epoch": [], "seg_loss": [], "tgt_sup_loss": [], "adv_loss": [], "domain_acc": [], "val_oa": []}
        self.best_val_oa = 0.0

    def train_epoch(self, epoch, alpha):
        self.seg.train()
        self.disc.train()
        loader_s = iter(self.src_loader)
        loader_t_label = iter(self.tgt_label_loader)
        loader_t_unlabel = iter(self.tgt_unlabel_loader)

        num_batches = min(len(self.src_loader), len(self.tgt_unlabel_loader))
        if self.args.max_batches_per_epoch > 0:
            num_batches = min(num_batches, self.args.max_batches_per_epoch)

        total_seg_loss = 0
        total_tgt_sup_loss = 0
        total_adv_loss = 0
        total_domain_acc = 0
        valid_batches = 0

        pbar = tqdm.tqdm(range(num_batches), desc=f"Epoch {epoch+1}")
        for _ in pbar:
            img_s, lbl_s = next(loader_s)
            img_s, lbl_s = img_s.to(self.device), lbl_s.to(self.device)

            try:
                img_t_label, lbl_t_label = next(loader_t_label)
            except StopIteration:
                loader_t_label = iter(self.tgt_label_loader)
                img_t_label, lbl_t_label = next(loader_t_label)
            img_t_label, lbl_t_label = img_t_label.to(self.device), lbl_t_label.to(self.device)

            try:
                img_t_unlabel, _ = next(loader_t_unlabel)
            except StopIteration:
                loader_t_unlabel = iter(self.tgt_unlabel_loader)
                img_t_unlabel, _ = next(loader_t_unlabel)
            img_t_unlabel = img_t_unlabel.to(self.device)

            # Check if source labels are all ignore_index
            if (lbl_s != self.args.ignore_index).sum() == 0:
                continue

            # ========== Discriminator Training ==========
            self.opt_disc.zero_grad()
            with torch.no_grad():
                if self.args.feature_level_adv:
                    _, feat_s = self.seg(img_s, return_feat=True)
                    _, feat_t = self.seg(img_t_unlabel, return_feat=True)
                    d_in_s = feat_s.detach()
                    d_in_t = feat_t.detach()
                else:
                    out_s = self.seg(img_s)
                    out_t = self.seg(img_t_unlabel)
                    d_in_s = F.softmax(out_s, dim=1).detach()
                    d_in_t = F.softmax(out_t, dim=1).detach()
            domain_pred_s = self.disc(d_in_s)
            domain_pred_t = self.disc(d_in_t)
            domain_loss = self.domain_loss_fn(domain_pred_s, torch.zeros_like(domain_pred_s)) + \
                          self.domain_loss_fn(domain_pred_t, torch.ones_like(domain_pred_t))
            domain_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.disc.parameters(), self.args.clip_grad)
            self.opt_disc.step()
            domain_acc = ((domain_pred_s < 0.5).float().mean() + (domain_pred_t > 0.5).float().mean()).item() / 2

            # ========== Generator (Segmentation) Training ==========
            self.opt_seg.zero_grad()
            out_s = self.seg(img_s)
            out_s = torch.clamp(out_s, min=-10, max=10)
            seg_loss = self.seg_loss_fn(out_s, lbl_s)

            if torch.isnan(seg_loss) or torch.isinf(seg_loss):
                continue

            out_t_label = self.seg(img_t_label)
            out_t_label = torch.clamp(out_t_label, min=-10, max=10)
            tgt_sup_loss = self.seg_loss_fn(out_t_label, lbl_t_label) * self.args.target_sup_weight

            if self.args.feature_level_adv:
                _, feat_s = self.seg(img_s, return_feat=True)
                _, feat_t = self.seg(img_t_unlabel, return_feat=True)
                d_in_s_adv = grad_reverse(feat_s, alpha)
                d_in_t_adv = grad_reverse(feat_t, alpha)
            else:
                out_s = self.seg(img_s)
                out_t = self.seg(img_t_unlabel)
                prob_s = F.softmax(out_s, dim=1)
                prob_t = F.softmax(out_t, dim=1)
                d_in_s_adv = grad_reverse(prob_s, alpha)
                d_in_t_adv = grad_reverse(prob_t, alpha)

            domain_pred_s_adv = self.disc(d_in_s_adv)
            domain_pred_t_adv = self.disc(d_in_t_adv)
            adv_loss = self.domain_loss_fn(domain_pred_s_adv, torch.ones_like(domain_pred_s_adv)) + \
                       self.domain_loss_fn(domain_pred_t_adv, torch.ones_like(domain_pred_t_adv))
            adv_loss = adv_loss / 2

            total_loss = seg_loss + tgt_sup_loss + adv_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.seg.parameters(), self.args.clip_grad)
            self.opt_seg.step()

            total_seg_loss += seg_loss.item()
            total_tgt_sup_loss += tgt_sup_loss.item()
            total_adv_loss += adv_loss.item()
            total_domain_acc += domain_acc
            valid_batches += 1

            pbar.set_postfix(Seg=seg_loss.item(), TgtSup=tgt_sup_loss.item(), Adv=adv_loss.item(), DAcc=domain_acc)

        valid_batches = max(valid_batches, 1)
        return (total_seg_loss/valid_batches, total_tgt_sup_loss/valid_batches,
                total_adv_loss/valid_batches, total_domain_acc/valid_batches)

    @torch.no_grad()
    def validate(self):
        val_size = max(int(0.2 * len(self.target_labeled_dataset)), 1)
        indices = np.random.choice(len(self.target_labeled_dataset), val_size, replace=False)
        val_set = torch.utils.data.Subset(self.target_labeled_dataset, indices)
        val_loader = DataLoader(val_set, batch_size=self.args.batch, shuffle=False, num_workers=0)
        self.seg.eval()
        total_correct = 0
        total_pixels = 0
        for img, lbl in val_loader:
            img, lbl = img.to(self.device), lbl.to(self.device)
            out = self.seg(img)
            pred = out.argmax(dim=1)
            mask = (lbl != self.args.ignore_index)
            total_correct += (pred[mask] == lbl[mask]).sum().item()
            total_pixels += mask.sum().item()
        oa = total_correct / total_pixels if total_pixels > 0 else 0
        return oa

    def train(self):
        for epoch in range(self.args.epochs):
            if epoch < self.args.adv_start_epoch:
                alpha = 0.0
            else:
                ramp = min(1.0, (epoch - self.args.adv_start_epoch + 1) / self.args.adv_ramp_epochs)
                alpha = self.args.lambda_adv_max * ramp

            seg_loss, tgt_sup_loss, adv_loss, dacc = self.train_epoch(epoch, alpha)
            self.sched_seg.step()
            lr = self.opt_seg.param_groups[0]['lr']

            if (epoch + 1) % 5 == 0 or epoch == 0:
                val_oa = self.validate()
            else:
                val_oa = self.history["val_oa"][-1] if self.history["val_oa"] else 0.0

            print(f"Epoch {epoch+1:3d} | Seg Loss: {seg_loss:.4f} | Tgt Sup: {tgt_sup_loss:.4f} | "
                  f"Adv Loss: {adv_loss:.4f} | DAcc: {dacc:.4f} | Val OA: {val_oa:.4f} | LR: {lr:.2e} | Alpha: {alpha:.4f}")

            self.history["epoch"].append(epoch+1)
            self.history["seg_loss"].append(seg_loss)
            self.history["tgt_sup_loss"].append(tgt_sup_loss)
            self.history["adv_loss"].append(adv_loss)
            self.history["domain_acc"].append(dacc)
            self.history["val_oa"].append(val_oa)

            if val_oa > self.best_val_oa:
                self.best_val_oa = val_oa
                torch.save(self.seg.state_dict(), self.args.model_out)
                print(f"  -> Saved best model (Val OA={val_oa:.4f})")

            torch.cuda.empty_cache()
            gc.collect()

            if epoch > 30 and max(self.history["val_oa"][-15:]) <= self.best_val_oa - 0.01:
                print(f"Early stopping at epoch {epoch+1}")
                break

        df = pd.DataFrame(self.history)
        df.to_csv(self.args.model_out.replace('.pth', '_history.csv'), index=False)
        print(f"Training complete, best target domain validation OA: {self.best_val_oa:.4f}")

if __name__ == "__main__":
    args = get_args()
    trainer = SemiDANN(args)
    trainer.train()
