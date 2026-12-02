"""
RANK THE 9 GRAPH-SIGNAL MODELS  (paper Step A: "which model gives the best VFR pictures?")

For each of the 9 files in Drive/EEG_Pipeline_Project/vfr_9models/ the SAME network is trained and tested
in exactly the same way, so the only thing that changes is the VFR model.
Networks (as in the paper): ResNet-50 and a Vision Transformer (ViT), both trained from scratch.

Fair test rules
  * person-wise 5-fold cross-validation: all clips of one person are in the test side together
    (the model never sees the test person's other clips while training)
  * the SAME folds for all 9 models
  * score = balanced accuracy and AUC per PERSON (average the model's answer over the person's clips)
    (balanced accuracy because ~65% of people are PD; always saying "PD" would give 65% but 50% balanced)
  * the 3 channels (TP8, PO8, P6) are the 3 input layers of the picture

Output: Drive/EEG_Pipeline_Project/vfr_9models/rank_results.csv  (one row per model x fold, saved as it goes)
        and a printed + saved summary table / bar chart.
If Colab stops, run again: finished (model, fold) pairs are skipped.
"""

import os
import time
import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

# ============================== CONFIG ==============================
DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
VFR_DIR = os.path.join(DRIVE_BASE, 'vfr_9models')
RESULTS_CSV = os.path.join(VFR_DIR, 'rank_results.csv')
MODELS = [f"{vg}-{pool}" for vg in ['WNVG', 'NVG', 'HVG'] for pool in ['max', 'min', 'avg']]

ARCHS = ['resnet50', 'vit']   # run order. 'cnn' (small, fast) also works. Use ['resnet50'] first if short of time.
N_FOLDS = 5
EPOCHS = 12
BATCH = 128
LR = {'resnet50': 1e-3, 'vit': 5e-4, 'cnn': 2e-3}
WD = {'resnet50': 1e-3, 'vit': 5e-2, 'cnn': 1e-3}
SEED = 0
DROP_ARTIFACTS = False      # True = drop clips whose biggest amplitude is above MAX_PEAK_UV
MAX_PEAK_UV = 300.0
# ====================================================================


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


class SmallCNN(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.f = nn.Sequential(block(in_ch, 16), block(16, 32), block(32, 64), block(64, 64))   # 64 -> 4
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.f(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(self.drop(x))


class TinyViT(nn.Module):
    """Vision Transformer: cut the 64x64 picture into 8x8 patches (64 tokens), 6 transformer layers."""
    def __init__(self, in_ch, img=64, patch=8, dim=192, depth=6, heads=3):
        super().__init__()
        self.patch = nn.Conv2d(in_ch, dim, patch, stride=patch)
        n = (img // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.1, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, 2)

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        return self.fc(self.norm(self.enc(t)[:, 0]))


def build_net(arch, in_ch):
    if arch == 'resnet50':
        import torchvision
        net = torchvision.models.resnet50(weights=None, num_classes=2)
        net.conv1 = nn.Conv2d(in_ch, 64, 3, stride=1, padding=1, bias=False)   # small 64x64 input
        return net
    if arch == 'vit':
        return TinyViT(in_ch)
    return SmallCNN(in_ch)


def load_model_file(name):
    with h5py.File(os.path.join(VFR_DIR, f"vfr_{name}.h5"), 'r') as f:
        X = f['VFR'][:]                                   # float16, already log1p
        y = f['y'][:].astype(int)
        subj = np.array([_s(v) for v in f['subject'][:]])
        ds = np.array([_s(v) if isinstance(v, bytes) else str(v) for v in f['dataset'][:]])
        peak = f['peak_uv'][:]
    return X, y, np.array([f"{d}|{s}" for d, s in zip(ds, subj)]), peak


def train_eval(arch, Xtr, ytr, Xte, dev):
    mean = Xtr.astype(np.float32).mean(axis=(0, 2, 3), keepdims=True)
    std = Xtr.astype(np.float32).std(axis=(0, 2, 3), keepdims=True) + 1e-6
    norm = lambda a: ((a.astype(np.float32) - mean) / std)
    Xtr_t = torch.from_numpy(norm(Xtr)); Xte_t = torch.from_numpy(norm(Xte))
    ytr_t = torch.from_numpy(ytr)
    torch.manual_seed(SEED)
    net = build_net(arch, Xtr.shape[1]).to(dev)
    cnt = np.bincount(ytr, minlength=2).astype(np.float32)
    w = torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR[arch], weight_decay=WD[arch])
    steps = EPOCHS * int(np.ceil(len(Xtr) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR[arch], total_steps=steps)
    g = torch.Generator().manual_seed(SEED)
    scaler = torch.amp.GradScaler('cuda', enabled=(dev == 'cuda'))
    for _ in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            xb, yb = Xtr_t[idx].to(dev), ytr_t[idx].to(dev)
            opt.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
                loss = F.cross_entropy(net(xb).float(), yb, weight=w)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xte_t), 512):
            out.append(torch.softmax(net(Xte_t[i:i + 512].to(dev)).float(), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def person_metrics(p, y, subj):
    df = pd.DataFrame({'p': p, 'y': y, 's': subj})
    g = df.groupby('s').agg(p=('p', 'mean'), y=('y', 'first'))
    out = {'n_people': len(g)}
    out['person_bal_acc'] = balanced_accuracy_score(g.y, (g.p > 0.5).astype(int))
    out['person_auc'] = roc_auc_score(g.y, g.p) if g.y.nunique() == 2 else np.nan
    out['clip_bal_acc'] = balanced_accuracy_score(y, (p > 0.5).astype(int))
    out['clip_auc'] = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return out


def summarize(df):
    s = df.groupby(['arch', 'model'])[['person_bal_acc', 'person_auc', 'clip_bal_acc', 'clip_auc']].agg(['mean', 'std']).round(3)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.sort_values(['arch', 'person_auc_mean'], ascending=[True, False])
    return s


def main():
    if not os.path.ismount('/content/drive'):
        try:
            from google.colab import drive
            drive.mount('/content/drive')
        except Exception as e:
            print(f"Could not mount Drive automatically: {e}")
        if not os.path.ismount('/content/drive'):
            raise RuntimeError("Google Drive is not mounted. Mount it and run again.")
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("device:", dev, "(GPU in Colab: Runtime > Change runtime type > T4 GPU makes this much faster)" if dev == 'cpu' else "")
    done = pd.read_csv(RESULTS_CSV) if os.path.exists(RESULTS_CSV) else pd.DataFrame()
    if len(done) and 'arch' not in done.columns:
        done['arch'] = 'cnn'
    done_keys = set(zip(done['arch'], done['model'], done['fold'])) if len(done) else set()

    folds = None
    for arch in ARCHS:
        for name in MODELS:
            if all((arch, name, k) in done_keys for k in range(N_FOLDS)):
                print(f"{arch} {name}: already done, skipping"); continue
            X, y, subj, peak = load_model_file(name)
            keep = (peak < MAX_PEAK_UV) if DROP_ARTIFACTS else np.ones(len(y), bool)
            X, y, subj = X[keep], y[keep], subj[keep]
            if folds is None:                                 # same folds for every model and network
                cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                folds = list(cv.split(np.zeros(len(y)), y, subj))
            print(f"\n[{arch}] {name}: {len(y)} clips, {len(np.unique(subj))} people")
            for k, (tr, te) in enumerate(folds):
                if (arch, name, k) in done_keys:
                    continue
                t0 = time.time()
                p = train_eval(arch, X[tr], y[tr], X[te], dev)
                m = person_metrics(p, y[te], subj[te])
                row = {'arch': arch, 'model': name, 'fold': k, **m}
                print(f"  fold {k}: person bal-acc {m['person_bal_acc']:.3f}  AUC {m['person_auc']:.3f}  ({time.time() - t0:.0f}s)")
                done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                done.to_csv(RESULTS_CSV + '.tmp', index=False); os.replace(RESULTS_CSV + '.tmp', RESULTS_CSV)

    s = summarize(done)
    print("\n=========== RANKING per network (best first, by person-level AUC) ===========")
    print(s[['person_auc_mean', 'person_auc_std', 'person_bal_acc_mean', 'person_bal_acc_std']].to_string())
    s.to_csv(os.path.join(VFR_DIR, 'rank_summary.csv'))
    try:
        import matplotlib.pyplot as plt
        archs = [a for a in ARCHS if a in s.index.get_level_values(0)]
        fig, axs = plt.subplots(1, len(archs), figsize=(5.5 * len(archs), 4), squeeze=False)
        for ax, a in zip(axs[0], archs):
            ss = s.loc[a].iloc[::-1]
            ax.barh(ss.index, ss['person_auc_mean'], xerr=ss['person_auc_std'], color='#2a78d6', alpha=0.85)
            ax.axvline(0.5, color='k', ls='--', lw=0.8)
            ax.set_title(a); ax.set_xlabel('person AUC (0.5 = guessing)')
        fig.suptitle('Which of the 9 graph-signal models separates PD from control best?')
        fig.tight_layout(); fig.savefig(os.path.join(VFR_DIR, 'rank_chart.png'), dpi=130); plt.show()
    except Exception as e:
        print("chart skipped:", e)
    print("Saved in", VFR_DIR)


if __name__ == '__main__':
    main()
