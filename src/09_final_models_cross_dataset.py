"""
STEP B-3:  FINAL MODELS ON THE SELECTED CHANNELS:  ResNet-50  +  conventional ViT-B/16  +  their ENSEMBLE

Training : dataset A (all clips)            Testing : dataset B (never seen in channel selection or training)
Inputs   : (1) 'stack'  = the top-3 channels stacked as the 3 layers of one picture
           (2) 'single' = the best single channel, copied into the 3 layers   (baseline)
Models   : ResNet-50 (ImageNet-pretrained) and ViT-B/16 (ImageNet-pretrained, the standard Vision Transformer)
           both fed 224 x 224 pictures (the 64 x 64 VFR is enlarged), fine-tuned with the same recipe for every input
Ensemble : average of the ResNet-50 and ViT-B/16 probabilities (equal weights, nothing tuned on dataset B)

Scores (person level = average each person's clip answers): AUC and balanced accuracy, with a 95% interval
from re-sampling the test people 1000 times. Predictions are saved so nothing has to be re-trained.
Output: Drive/EEG_Pipeline_Project/vfr_channels/final_preds/*.npz   and   final_results.csv
Resumable: a finished (input, model) is skipped.

If the pretrained weights cannot be downloaded the script says so loudly and trains from scratch instead
(then the result is NOT a pretrained result).
"""

import os
import sys
import json
import time
import subprocess
import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

# ============================== CONFIG ==============================
DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
CH_DIR = os.path.join(DRIVE_BASE, 'vfr_channels')
PRED_DIR = os.path.join(CH_DIR, 'final_preds')
CHANNELS = None             # None = read selected_channels.json from step B-2; or e.g. ['TP8', 'PO8', 'P6']
INPUTS = ['stack', 'single']
ARCHS = ['resnet50', 'vitb16']
PRETRAINED = True
RES = 224
EPOCHS = {'resnet50': 6, 'vitb16': 5}
LR = {'resnet50': 3e-4, 'vitb16': 3e-5}
WD = {'resnet50': 1e-4, 'vitb16': 0.05}
BATCH = 64
SEED = 0
N_BOOT = 1000
# ====================================================================


def split_datasets(dataset, group):
    u = sorted(set(dataset))
    if len(u) != 2:
        raise RuntimeError(f"expected 2 datasets, found {u}")
    if 'A' in u and 'B' in u:
        return 'A', 'B'
    cnt = {d: len(set(group[dataset == d])) for d in u}
    big = max(cnt, key=cnt.get)
    return big, [d for d in u if d != big][0]


def build_net(arch):
    if arch == 'resnet50':
        import torchvision
        try:
            w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if PRETRAINED else None
            net = torchvision.models.resnet50(weights=w)
        except Exception as e:
            print(f"  !!! could not load pretrained ResNet-50 ({e}); training FROM SCRATCH instead !!!")
            net = torchvision.models.resnet50(weights=None)
        net.fc = nn.Linear(net.fc.in_features, 2)
        return net
    try:
        import timm
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm'], check=True)
        import timm
    try:
        return timm.create_model('vit_base_patch16_224', pretrained=PRETRAINED, num_classes=2)
    except Exception as e:
        print(f"  !!! could not load pretrained ViT-B/16 ({e}); training FROM SCRATCH instead !!!")
        return timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=2)


def up(xb):
    return F.interpolate(xb, size=(RES, RES), mode='bilinear', align_corners=False) if RES != xb.shape[-1] else xb


def train_predict(arch, Xtr, ytr, Xte, dev):
    mean = Xtr.astype(np.float32).mean(axis=(0, 2, 3), keepdims=True)
    std = Xtr.astype(np.float32).std(axis=(0, 2, 3), keepdims=True) + 1e-6
    tr = torch.from_numpy((Xtr.astype(np.float32) - mean) / std)
    te = torch.from_numpy((Xte.astype(np.float32) - mean) / std)
    yt = torch.from_numpy(ytr)
    torch.manual_seed(SEED)
    net = build_net(arch).to(dev)
    cnt = np.bincount(ytr, minlength=2).astype(np.float32)
    w = torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR[arch], weight_decay=WD[arch])
    steps = EPOCHS[arch] * int(np.ceil(len(tr) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR[arch], total_steps=steps, pct_start=0.2)
    scaler = torch.amp.GradScaler('cuda', enabled=(dev == 'cuda'))
    g = torch.Generator().manual_seed(SEED)
    for ep in range(EPOCHS[arch]):
        net.train()
        perm = torch.randperm(len(tr), generator=g)
        tot, nb = 0.0, 0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            xb, yb = up(tr[idx].to(dev)), yt[idx].to(dev)
            opt.zero_grad()
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
                loss = F.cross_entropy(net(xb).float(), yb, weight=w)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss); nb += 1
        print(f"    epoch {ep + 1}/{EPOCHS[arch]}  train loss {tot / max(nb, 1):.3f}")
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(te), 128):
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
                lo = net(up(te[i:i + 128].to(dev))).float()
            out.append(torch.softmax(lo, 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def person_table(p, y, grp):
    return pd.DataFrame({'p': p, 'y': y, 'g': grp}).groupby('g').agg(p=('p', 'mean'), y=('y', 'first'))


def score(p, y, grp, seed=0):
    t = person_table(p, y, grp)
    auc = roc_auc_score(t.y, t.p)
    bal = balanced_accuracy_score(t.y, (t.p > 0.5).astype(int))
    rng = np.random.default_rng(seed)
    aucs = []
    pv, yv = t.p.values, t.y.values
    for _ in range(N_BOOT):
        i = rng.integers(0, len(t), len(t))
        if len(np.unique(yv[i])) == 2:
            aucs.append(roc_auc_score(yv[i], pv[i]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {'person_auc': auc, 'auc_ci_low': lo, 'auc_ci_high': hi, 'person_bal_acc': bal,
            'clip_auc': roc_auc_score(y, p), 'n_people': len(t)}


def load_channel(ch):
    with h5py.File(os.path.join(CH_DIR, f"vfr_{ch}.h5"), 'r') as f:
        return f['VFR'][:]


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
    os.makedirs(PRED_DIR, exist_ok=True)
    chans = CHANNELS or json.load(open(os.path.join(CH_DIR, 'selected_channels.json')))
    assert len(chans) == 3, "the pretrained networks take 3 input layers: use exactly 3 channels"
    print("channels:", chans)
    m = np.load(os.path.join(CH_DIR, 'meta.npz'))
    y = m['y'].astype(int)
    ds = m['dataset']
    grp = np.array([f"{d}|{s}" for d, s in zip(ds, m['subject'])])
    tr_ds, te_ds = split_datasets(ds, grp)
    tr, te = np.where(ds == tr_ds)[0], np.where(ds == te_ds)[0]
    print(f"train on '{tr_ds}': {len(tr)} clips, {len(set(grp[tr]))} people | "
          f"test on '{te_ds}': {len(te)} clips, {len(set(grp[te]))} people")

    pics = {c: load_channel(c) for c in chans}
    data = {'stack': np.stack([pics[c] for c in chans], axis=1),
            'single': np.repeat(pics[chans[0]][:, None], 3, axis=1)}      # chans[0] = best channel
    for inp in INPUTS:
        for arch in ARCHS:
            path = os.path.join(PRED_DIR, f"{inp}__{arch}.npz")
            if os.path.exists(path):
                print(f"[{inp} / {arch}] already done, skipping"); continue
            print(f"\n[{inp} / {arch}] training ...")
            t0 = time.time()
            p = train_predict(arch, data[inp][tr], y[tr], data[inp][te], dev)
            np.savez(path + '.tmp.npz', p=p, y=y[te], g=grp[te]); os.replace(path + '.tmp.npz', path)
            print(f"  done in {(time.time() - t0) / 60:.1f} min")

    rows = []
    for inp in INPUTS:
        preds = {}
        for arch in ARCHS:
            z = np.load(os.path.join(PRED_DIR, f"{inp}__{arch}.npz"))
            preds[arch] = z['p']; yy, gg = z['y'], z['g']
        preds['ensemble'] = np.mean([preds[a] for a in ARCHS], axis=0)
        for name, p in preds.items():
            rows.append({'input': inp, 'model': name, **score(p, yy, gg)})
    res = pd.DataFrame(rows).round(3)
    res.to_csv(os.path.join(CH_DIR, 'final_results.csv'), index=False)
    print(f"\n=========== TEST ON DATASET {te_ds} (trained on {tr_ds}) ===========")
    print(res.to_string(index=False))
    print("\nperson_auc with 95% interval over test people; 0.5 = guessing. Compare 'ensemble' with each single model "
          "and 'stack' with 'single'. Overlapping intervals = no clear difference.")


if __name__ == '__main__':
    main()
