"""
STEP B-2:  SCREEN ALL 60 CHANNELS  ->  pick the best channels

For each channel, a quick small CNN is trained on that channel's VFR pictures and scored with person-wise
5-fold cross-validation INSIDE DATASET A ONLY. Dataset B is not touched here: it is kept for the final test, so
the channel choice never sees it (this avoids an inflated final score).

Output (Drive/EEG_Pipeline_Project/vfr_channels/):
   screen_results.csv       one row per channel x fold
   screen_ranking.csv       channels ranked by mean person-level AUC
   selected_channels.json   the top K channels (used by stepB3_final_models.py)
   screen_chart.png
This small CNN only SCREENS. The final numbers come from ResNet-50 / ViT / ensemble in step B-3.
Resumable: finished channels are skipped.
"""

import os
import json
import glob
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
CH_DIR = os.path.join(DRIVE_BASE, 'vfr_channels')
TOP_K = 3                   # how many channels to keep (3 fits the pretrained networks' 3 input layers)
N_FOLDS = 5
EPOCHS = 12
BATCH = 128
LR = 2e-3
SEED = 0
TRAIN_DATASET = None        # None = automatic: the dataset with more people (A) is used here
# ====================================================================


class SmallCNN(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.f = nn.Sequential(block(in_ch, 16), block(16, 32), block(32, 64), block(64, 64))
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = F.adaptive_avg_pool2d(self.f(x), 1).flatten(1)
        return self.fc(self.drop(x))


def split_datasets(dataset, group):
    """Returns (train_label, test_label): 'A' and 'B' if present, otherwise the dataset with more people first."""
    u = sorted(set(dataset))
    if len(u) != 2:
        raise RuntimeError(f"expected 2 datasets, found {u}")
    if 'A' in u and 'B' in u:
        return 'A', 'B'
    cnt = {d: len(set(group[dataset == d])) for d in u}
    big = max(cnt, key=cnt.get)
    return big, [d for d in u if d != big][0]


def load_meta():
    m = np.load(os.path.join(CH_DIR, 'meta.npz'))
    y = m['y'].astype(int)
    ds = m['dataset']
    grp = np.array([f"{d}|{s}" for d, s in zip(ds, m['subject'])])
    return y, ds, grp


def train_eval(Xtr, ytr, Xte, dev):
    mean, std = Xtr.astype(np.float32).mean(), Xtr.astype(np.float32).std() + 1e-6
    tr = torch.from_numpy(((Xtr.astype(np.float32) - mean) / std)[:, None])
    te = torch.from_numpy(((Xte.astype(np.float32) - mean) / std)[:, None])
    yt = torch.from_numpy(ytr)
    torch.manual_seed(SEED)
    net = SmallCNN(1).to(dev)
    cnt = np.bincount(ytr, minlength=2).astype(np.float32)
    w = torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * int(np.ceil(len(tr) / BATCH)))
    g = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(tr), generator=g)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            F.cross_entropy(net(tr[idx].to(dev)), yt[idx].to(dev), weight=w).backward()
            opt.step(); sched.step()
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(te), 512):
            out.append(torch.softmax(net(te[i:i + 512].to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def person_auc_bal(p, y, grp):
    df = pd.DataFrame({'p': p, 'y': y, 'g': grp}).groupby('g').agg(p=('p', 'mean'), y=('y', 'first'))
    return roc_auc_score(df.y, df.p), balanced_accuracy_score(df.y, (df.p > 0.5).astype(int))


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
    print("device:", dev)
    y, ds, grp = load_meta()
    train_ds, test_ds = split_datasets(ds, grp)
    if TRAIN_DATASET:
        train_ds = TRAIN_DATASET
    sel = np.where(ds == train_ds)[0]
    print(f"Screening on dataset '{train_ds}' only: {len(sel)} clips, {len(set(grp[sel]))} people "
          f"(dataset '{test_ds}' is NOT used here)")
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(np.zeros(len(sel)), y[sel], grp[sel]))

    files = sorted(glob.glob(os.path.join(CH_DIR, 'vfr_*.h5')))
    channels = [os.path.basename(p)[4:-3] for p in files]
    res_csv = os.path.join(CH_DIR, 'screen_results.csv')
    done = pd.read_csv(res_csv) if os.path.exists(res_csv) else pd.DataFrame()
    done_keys = set(zip(done['channel'], done['fold'])) if len(done) else set()
    for ci, ch in enumerate(channels, 1):
        if all((ch, k) in done_keys for k in range(N_FOLDS)):
            continue
        with h5py.File(os.path.join(CH_DIR, f"vfr_{ch}.h5"), 'r') as f:
            if not f.attrs.get('complete', False):
                print(f"{ch}: file incomplete, skipping"); continue
            X = f['VFR'][:][sel]
        t0 = time.time()
        for k, (tr, te) in enumerate(folds):
            if (ch, k) in done_keys:
                continue
            p = train_eval(X[tr], y[sel][tr], X[te], dev)
            auc, bal = person_auc_bal(p, y[sel][te], grp[sel][te])
            done = pd.concat([done, pd.DataFrame([{'channel': ch, 'fold': k, 'person_auc': auc, 'person_bal_acc': bal}])],
                             ignore_index=True)
            done.to_csv(res_csv + '.tmp', index=False); os.replace(res_csv + '.tmp', res_csv)
        r = done[done.channel == ch]
        print(f"[{ci}/{len(channels)}] {ch}: person AUC {r.person_auc.mean():.3f} +- {r.person_auc.std():.3f}  ({time.time() - t0:.0f}s)")

    rank = (done.groupby('channel')[['person_auc', 'person_bal_acc']].agg(['mean', 'std']))
    rank.columns = [f"{a}_{b}" for a, b in rank.columns]
    rank = rank.sort_values('person_auc_mean', ascending=False).round(3)
    rank.to_csv(os.path.join(CH_DIR, 'screen_ranking.csv'))
    print("\n=========== CHANNEL RANKING (dataset A only, small CNN) ===========")
    print(rank.head(15).to_string())
    top = list(rank.index[:TOP_K])
    with open(os.path.join(CH_DIR, 'selected_channels.json'), 'w') as f:
        json.dump(top, f)
    print(f"\nSelected top {TOP_K}: {top}   (saved selected_channels.json)")
    try:
        import matplotlib.pyplot as plt
        r2 = rank.iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, max(4, 0.17 * len(r2))))
        ax.barh(r2.index, r2['person_auc_mean'], xerr=r2['person_auc_std'], color='#2a78d6', alpha=0.85)
        ax.axvline(0.5, color='k', ls='--', lw=0.8)
        ax.set_xlabel('person-level AUC, dataset A only (0.5 = guessing)')
        ax.tick_params(axis='y', labelsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(CH_DIR, 'screen_chart.png'), dpi=130); plt.show()
    except Exception as e:
        print("chart skipped:", e)


if __name__ == '__main__':
    main()
