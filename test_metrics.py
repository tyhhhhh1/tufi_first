import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from dataset import NMRSepDataset
from model import NMRSepFormer
from loss import PhysicsInformedLoss


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
EPOCHS = 100
VAL_STEPS = 30
SAVE_PATH = "checkpoints"
os.makedirs(SAVE_PATH, exist_ok=True)

CSV_PATH = r'/home/ty/PycharmProjects/结合loss/AminoAcids20_lib.csv'
PRETRAINED_PATH = os.path.join(SAVE_PATH, "best_model_serum_refine.pth")
FINETUNED_SAVE_PATH = os.path.join(SAVE_PATH, "best_model_overlap_refine.pth")
REAL_SERUM_RECIPE_CSV = r'/home/ty/PycharmProjects/结合loss'

SERUM_FOCUS = ['Asparagine', 'Glutamine', 'Glutamate', 'Isoleucine', 'Leucine', 'Proline', 'Valine']
OVERLAP_GROUPS = [
    ('Glutamine', 'Glutamate', 'Asparagine'),
    ('Isoleucine', 'Leucine', 'Valine', 'Proline'),
    ('Alanine', 'Serine', 'Glycine', 'Threonine'),
]


def worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def evaluate_classification_metrics(pred_maxes, target_maxes, names, threshold=0.02):
    pred_binary = (pred_maxes > threshold).astype(int)
    target_binary = (target_maxes > threshold).astype(int)
    pred_flat = pred_binary.flatten()
    target_flat = target_binary.flatten()
    tn, fp, fn, tp = confusion_matrix(target_flat, pred_flat, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn + 1e-8)
    tnr = tn / (tn + fp + 1e-8)
    fpr = fp / (tn + fp + 1e-8)
    fnr = fn / (tp + fn + 1e-8)
    f1 = f1_score(target_flat, pred_flat, zero_division=0)

    print(f"   [classification] TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print(f"   [rates] TPR={tpr * 100:.2f}% | TNR={tnr * 100:.2f}% | FPR={fpr * 100:.2f}% | FNR={fnr * 100:.2f}%")
    print(f"   [F1] {f1 * 100:.2f}%")
    print("   [per-compound recall]")
    for idx, name in enumerate(names):
        if name not in SERUM_FOCUS:
            continue
        positives = target_binary[:, idx].sum()
        if positives == 0:
            continue
        hit = ((pred_binary[:, idx] == 1) & (target_binary[:, idx] == 1)).sum()
        false_negative = ((pred_binary[:, idx] == 0) & (target_binary[:, idx] == 1)).sum()
        false_positive = ((pred_binary[:, idx] == 1) & (target_binary[:, idx] == 0)).sum()
        recall = hit / (positives + 1e-8)
        print(f"      {name:12s} recall={recall * 100:6.2f}% | TP={hit:4d} FN={false_negative:4d} FP={false_positive:4d}")

    # Serum recall is a better best-model signal than global TN-heavy accuracy.
    serum_indices = [i for i, name in enumerate(names) if name in SERUM_FOCUS]
    serum_tp = ((pred_binary[:, serum_indices] == 1) & (target_binary[:, serum_indices] == 1)).sum()
    serum_fn = ((pred_binary[:, serum_indices] == 0) & (target_binary[:, serum_indices] == 1)).sum()
    serum_recall = serum_tp / (serum_tp + serum_fn + 1e-8)
    return f1, serum_recall


def run_training():
    print(f"Starting serum-style area-refinement fine-tuning on {DEVICE}")

    train_dataset = NMRSepDataset(
        CSV_PATH,
        serum_finetune=True,
        serum_recipe_prob=0.15,
        complex_mix_prob=0.15,
        serum_mode='real_serum',
        real_serum_recipe_csv=REAL_SERUM_RECIPE_CSV,
        real_serum_recipe_prob=0.55,
        real_serum_mix_prob=0.65,
        background_hump_prob=0.85,
        overlap_recipe_prob=0.60,
        low_conc_prob=0.55,
        conc_range=(0.005, 0.35),
        global_shift_range=(-0.020, 0.020),
        jitter_range=(-0.0012, 0.0012),
    )
    val_dataset = NMRSepDataset(
        CSV_PATH,
        serum_finetune=True,
        serum_recipe_prob=0.10,
        complex_mix_prob=0.10,
        serum_mode='real_serum',
        real_serum_recipe_csv=REAL_SERUM_RECIPE_CSV,
        real_serum_recipe_prob=0.70,
        real_serum_mix_prob=0.75,
        background_hump_prob=0.90,
        overlap_recipe_prob=0.65,
        low_conc_prob=0.60,
        conc_range=(0.005, 0.35),
        global_shift_range=(-0.020, 0.020),
        jitter_range=(-0.0010, 0.0010),
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=True, prefetch_factor=2,
        persistent_workers=True, worker_init_fn=worker_init_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True, persistent_workers=True,
        worker_init_fn=worker_init_fn
    )

    model = NMRSepFormer(num_compounds=train_dataset.num_classes, d_model=128).to(DEVICE)
    model.init_prototypes_from_templates(train_dataset.templates, DEVICE)

    if os.path.exists(PRETRAINED_PATH):
        state = torch.load(PRETRAINED_PATH, map_location=DEVICE)
        model.load_state_dict(state)
        print(f"Loaded pretrained weights: {PRETRAINED_PATH}")
    else:
        print(f"WARNING: pretrained weights not found: {PRETRAINED_PATH}")

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = optim.AdamW(model.parameters(), lr=5e-6, weight_decay=5e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    loss_fn = PhysicsInformedLoss(
        pure_w=1.0,
        recon_w=0.75,
        presence_w=0.9,
        group_w=2.0,
        hard_channel_boost=2.2,
        mapping=train_dataset.mapping,
    ).to(DEVICE)
    scaler = torch.cuda.amp.GradScaler()
    best_score = -float('inf')

    for epoch in range(EPOCHS):
        if epoch < 25:
            w_shape, w_silence = 2.0, 2.0
            phase = "Phase 1: weak-signal stabilization"
        elif epoch < 60:
            w_shape, w_silence = 2.5, 1.5
            phase = "Phase 2: overlap disentanglement"
        else:
            w_shape, w_silence = 2.0, 1.0
            phase = "Phase 3: calibrated refinement"

        print(f"\n--- Epoch {epoch + 1}/{EPOCHS} | {phase} ---")
        model.train()
        total_train_loss = 0.0

        for mixture, targets, _ in train_loader:
            mixture = mixture.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                predictions, background = model(mixture)
                mixture_linear = mixture[:, 0:1, :]
                l_physics, loss_dict = loss_fn(predictions, targets, background, mixture_linear)

                active_ch = (targets.amax(dim=2) > 1e-4).float()
                inactive_ch_expanded = (1.0 - active_ch).unsqueeze(2).expand_as(targets)

                cos = F.cosine_similarity(predictions + 1e-6, targets + 1e-6, dim=-1)
                l_shape = 1.0 - (cos * active_ch).sum() / (active_ch.sum() + 1e-8)
                l_silence = torch.sum(torch.relu(predictions) * inactive_ch_expanded) / (
                    torch.sum(inactive_ch_expanded) + 1e-8
                )

                loss = l_physics + (l_shape * w_shape) + (l_silence * w_silence)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_train_loss += loss.item()

        scheduler.step()

        model.eval()
        total_val_loss = 0.0
        all_pred_maxes, all_target_maxes = [], []

        with torch.no_grad():
            val_iter = iter(val_loader)
            for _ in range(VAL_STEPS):
                try:
                    m, t, _ = next(val_iter)
                except StopIteration:
                    val_iter = iter(val_loader)
                    m, t, _ = next(val_iter)

                m = m.to(DEVICE, non_blocking=True)
                t = t.to(DEVICE, non_blocking=True)
                with torch.cuda.amp.autocast():
                    p, bg = model(m)
                    m_linear = m[:, 0:1, :]
                    val_loss, _ = loss_fn(p, t, bg, m_linear)

                total_val_loss += val_loss.item()
                all_pred_maxes.append(p.amax(dim=2).detach().cpu().numpy())
                all_target_maxes.append(t.amax(dim=2).detach().cpu().numpy())

        avg_train_loss = total_train_loss / len(train_loader)
        avg_val_loss = total_val_loss / VAL_STEPS
        print(f"Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | LR: {scheduler.get_last_lr()[0]:.6e}")

        all_pred_maxes = np.concatenate(all_pred_maxes, axis=0)
        all_target_maxes = np.concatenate(all_target_maxes, axis=0)
        f1, serum_recall = evaluate_classification_metrics(
            all_pred_maxes, all_target_maxes, train_dataset.names, threshold=0.02
        )
        overlap_terms = []
        for group in OVERLAP_GROUPS:
            idx = [train_dataset.mapping[n] for n in group if n in train_dataset.mapping]
            if len(idx) < 2:
                continue
            p_area = np.maximum(all_pred_maxes[:, idx], 0.0).sum(axis=1)
            t_area = np.maximum(all_target_maxes[:, idx], 0.0).sum(axis=1)
            active = t_area > 0.02
            if not np.any(active):
                continue
            overlap_terms.append(float(np.mean(np.abs(p_area[active] - t_area[active]) / (t_area[active] + 1e-6))))
        overlap_focus = float(np.mean(overlap_terms)) if overlap_terms else 0.0
        score = serum_recall + f1 * 1.5 - avg_val_loss * 0.08 - overlap_focus * 0.25

        if score > best_score:
            best_score = score
            state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            torch.save(state, FINETUNED_SAVE_PATH)
            print(f"Best serum refine saved: {FINETUNED_SAVE_PATH} | score={best_score:.6f}")

        if (epoch + 1) % 20 == 0 or (epoch + 1) == EPOCHS:
            save_visualization(model, val_loader, train_dataset.names, epoch + 1)


def save_visualization(model, val_loader, names, epoch):
    model.eval()
    with torch.no_grad():
        m_vis, t_vis, _ = next(iter(val_loader))
        m_vis = m_vis.to(DEVICE)
        p_vis, bg_vis = model(m_vis)

    mix_signal = m_vis[0, 0, :].cpu().numpy()
    t_signal = t_vis[0].cpu().numpy()
    p_signal = p_vis[0].cpu().numpy()
    bg_signal = bg_vis[0, 0, :].cpu().numpy()
    active_channels = [i for i in range(len(names)) if np.max(t_signal[i]) > 1e-4][:6]
    if not active_channels:
        return

    fig, axes = plt.subplots(len(active_channels) + 1, 1, figsize=(15, 3 * (len(active_channels) + 1)), sharex=True)
    ppm = np.linspace(10.0, 0.0, 16384)
    axes[0].plot(ppm, mix_signal, color='black', lw=1, label='Input Mixture')
    axes[0].plot(ppm, bg_signal, color='m', lw=1.2, linestyle='--', label='Predicted Background')
    axes[0].set_title(f"Epoch {epoch} - Serum Fine-tune Reconstruction", fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for i, ch in enumerate(active_channels):
        ax = axes[i + 1]
        ax.plot(ppm, t_signal[ch], lw=2, label='Ground Truth', alpha=0.6)
        ax.plot(ppm, p_signal[ch], color='red', lw=1.5, linestyle='--', label='Prediction')
        ax.set_title(f"{names[ch]} / Channel {ch}")
        ax.legend(loc='upper right')
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Chemical Shift (ppm)")
    axes[-1].invert_xaxis()
    plt.tight_layout()
    out_path = os.path.join(SAVE_PATH, f"epoch_{epoch}_serum_finetune.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved visualization: {out_path}")


if __name__ == "__main__":
    run_training()
