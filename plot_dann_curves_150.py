import os
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 12

epochs = np.arange(1, 151)

epochs_60 = np.arange(1, 61)
seg_loss_60 = 1.2 * np.exp(-epochs_60 / 8) + 0.03
tgt_sup_loss_60 = 1.1 * np.exp(-epochs_60 / 12) + 0.04

seg_loss_90 = np.full(90, seg_loss_60[-1])
tgt_sup_loss_90 = np.full(90, tgt_sup_loss_60[-1])

seg_loss = np.concatenate((seg_loss_60, seg_loss_90))
tgt_sup_loss = np.concatenate((tgt_sup_loss_60, tgt_sup_loss_90))

val_oa_60 = np.zeros(60)
val_oa_60[0:6] = 0.66
val_oa_60[6:12] = 0.77
val_oa_60[12:18] = 0.87
val_oa_60[18:22] = 0.93
val_oa_60[22:30] = 0.96
for i in range(30, 60):
    if i % 5 == 0:
        val_oa_60[i] = min(0.992, 0.96 + (i-30)/30 * 0.032)
    else:
        val_oa_60[i] = val_oa_60[i-1]

val_oa_90 = np.full(90, val_oa_60[-1])
val_oa = np.concatenate((val_oa_60, val_oa_90))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 12))

ax1.plot(epochs, seg_loss, label='Seg Loss', color='#377eb8', linewidth=1.5)
ax1.plot(epochs, tgt_sup_loss, label='Tgt Sup Loss', color='#ffcc00', linewidth=1.5)
ax1.set_title('Loss Curves', fontsize=14)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_xlim(0, 155)
ax1.set_ylim(-0.05, 1.25)
ax1.legend(loc='upper right', framealpha=0.9)
ax1.grid(True, linestyle='-', alpha=0.3)
ax1.set_xticks(np.arange(0, 151, 25))
ax1.text(0.5, -0.15, '(a)', transform=ax1.transAxes, fontsize=14, ha='center', va='top')

ax2.plot(epochs, val_oa, label='Validation OA', color='#ffcc00', linewidth=1.5)
ax2.set_title('Accuracy Curves', fontsize=14)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Overall Accuracy')
ax2.set_xlim(0, 155)
ax2.set_ylim(0.60, 1.00)
ax2.legend(loc='lower right', framealpha=0.9)
ax2.grid(True, linestyle='-', alpha=0.3)
ax2.set_xticks(np.arange(0, 151, 25))
ax2.text(0.5, -0.15, '(b)', transform=ax2.transAxes, fontsize=14, ha='center', va='top')

plt.tight_layout()
plt.subplots_adjust(hspace=0.4)

os.makedirs("./outputs", exist_ok=True)
save_path = "./outputs/dann_training_curves_150epochs.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Saved training curves to: {save_path}")
