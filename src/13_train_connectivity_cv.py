"""
TRAIN ON THE CONNECTIVITY PICTURES (all 60 channels in one graph, one 60 x 60 picture per clip)

Same recipe, same people and SAME FOLDS as final_train.py, so the two results can be compared fold by fold:
   dataset A only (311 people, no duplicates), person-wise 5-fold CV, ResNet-50 + ViT-B/16 (both ImageNet-pretrained,
   224 x 224 input) + their ensemble (average of the two probabilities).

Input: the files made by make_conn_vfr.py.  SIGNALS below picks which one(s):
   one signal   -> the picture is copied into the 3 input layers
   three signals -> they become the 3 layers (for example delta, theta, alpha)

Output: Drive/EEG_Pipeline_Project/vfr_conn/conn_cv_results_<signals>.csv and conn_cv_folds_<signals>.csv  (+ predictions, resumable per fold)
If vfr_channels/final_cv_results.csv exists, the 3-channel result is printed next to it.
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
from sklearn.model_selection import StratifiedGroupKFold

# ============================== CONFIG ==============================
DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
CH_DIR = os.path.join(DRIVE_BASE, 'vfr_channels')
CONN_DIR = os.path.join(DRIVE_BASE, 'vfr_conn')
PRED_DIR = os.path.join(CONN_DIR, 'conn_preds_cv')
CHANNELS = None             # None = read selected_channels.json from step B-2; or e.g. ['TP8', 'PO8', 'P6']
BASELINE = 'delta'          # variants are compared fold by fold with this run (run it first)
SIGNALS = ['delta', 'alpha', 'wnvg_deg']   # step 3: band power + visibility graph as 3 layers
ARCHS = ['resnet50', 'vitb16']   # ResNet-50 folds are already saved and will be skipped
PRETRAINED = True
RES = 224
EPOCHS = {'resnet50': 6, 'vitb16': 5}
LR = {'resnet50': 3e-4, 'vitb16': 3e-5}
WD = {'resnet50': 1e-4, 'vitb16': 0.05}
BATCH = 64
SEED = 0
N_BOOT = 1000
N_FOLDS = 5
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


def load_conn(sig):
    with h5py.File(os.path.join(CONN_DIR, f"vfr_conn_{sig}.h5"), 'r') as f:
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
    assert len(SIGNALS) in (1, 3), "use one signal (copied to 3 layers) or exactly three (3 layers)"
    m = np.load(os.path.join(CH_DIR, 'meta.npz'))
    y_all = m['y'].astype(int)
    ds = m['dataset']
    grp_all = np.array([f"{d}|{s}" for d, s in zip(ds, m['subject'])])
    A, _ = split_datasets(ds, grp_all)
    sel = np.where(ds == A)[0]
    y, grp = y_all[sel], grp_all[sel]
    print(f"dataset '{A}' only: {len(sel)} clips, {len(set(grp))} people; signals: {SIGNALS}")

    layers = [load_conn(sg) for sg in SIGNALS]
    if len(layers[0]) != len(y_all):
        raise RuntimeError("connectivity file and meta.npz have different numbers of clips")
    layers = [l[sel] for l in layers]
    X = np.stack(layers, axis=1) if len(layers) == 3 else np.repeat(layers[0][:, None], 3, axis=1)
    tag = '+'.join(SIGNALS)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(cv.split(np.zeros(len(y)), y, grp))          # identical to final_train.py

    for arch in ARCHS:
        for k, (tr, te) in enumerate(folds):
            path = os.path.join(PRED_DIR, f"{tag}__{arch}__fold{k}.npz")
            if os.path.exists(path):
                print(f"[{tag} / {arch} / fold {k}] already done, skipping"); continue
            print(f"\n[{tag} / {arch} / fold {k + 1}/{N_FOLDS}] training ...")
            t0 = time.time()
            p = train_predict(arch, X[tr], y[tr], X[te], dev)
            np.savez(path + '.tmp.npz', p=p, y=y[te], g=grp[te]); os.replace(path + '.tmp.npz', path)
            print(f"  done in {(time.time() - t0) / 60:.1f} min")

    rows, pooled = [], []
    fp = {a: [np.load(os.path.join(PRED_DIR, f"{tag}__{a}__fold{k}.npz")) for k in range(N_FOLDS)] for a in ARCHS}
    for name in ARCHS + ['ensemble']:
        ps, ys, gs, aucs, bals = [], [], [], [], []
        for k in range(N_FOLDS):
            z0 = fp[ARCHS[0]][k]
            p = np.mean([fp[a][k]['p'] for a in ARCHS], axis=0) if name == 'ensemble' else fp[name][k]['p']
            t = person_table(p, z0['y'], z0['g'])
            aucs.append(roc_auc_score(t.y, t.p)); bals.append(balanced_accuracy_score(t.y, (t.p > 0.5).astype(int)))
            rows.append({'input': 'connectivity:' + tag, 'model': name, 'fold': k, 'person_auc': aucs[-1]})
            ps.append(p); ys.append(z0['y']); gs.append(z0['g'])
        s_ = score(np.concatenate(ps), np.concatenate(ys), np.concatenate(gs))
        pooled.append({'input': 'connectivity:' + tag, 'model': name, 'auc_mean_folds': np.mean(aucs),
                       'auc_std_folds': np.std(aucs, ddof=1), 'bal_acc_mean_folds': np.mean(bals),
                       'pooled_person_auc': s_['person_auc'], 'ci_low': s_['auc_ci_low'], 'ci_high': s_['auc_ci_high'],
                       'n_people': s_['n_people']})
    res = pd.DataFrame(pooled).round(3)
    res.to_csv(os.path.join(CONN_DIR, f'conn_cv_results_{tag}.csv'), index=False)
    pd.DataFrame(rows).round(3).to_csv(os.path.join(CONN_DIR, f'conn_cv_folds_{tag}.csv'), index=False)
    print(f"\n=========== CONNECTIVITY PICTURES: PERSON-WISE {N_FOLDS}-FOLD CV, DATASET {A} ONLY ===========")
    print(res.to_string(index=False))

    base_f = os.path.join(CONN_DIR, f'conn_cv_folds_{BASELINE}.csv')
    if tag != BASELINE and os.path.exists(base_f):
        bf = pd.read_csv(base_f)
        cf0 = pd.DataFrame(rows)
        print(f"\npaired difference per fold ({tag} minus {BASELINE}, person AUC; same people and folds):")
        for name in ARCHS + ['ensemble']:
            a = cf0[cf0.model == name].sort_values('fold').person_auc.values
            b = bf[bf.model == name].sort_values('fold').person_auc.values
            if len(a) == len(b):
                d = a - b
                print(f"  {name:9s} mean {d.mean():+.3f}   per fold {np.round(d, 3).tolist()}")
    other = os.path.join(CH_DIR, 'final_cv_results.csv')
    otherf = os.path.join(CH_DIR, 'final_cv_folds.csv')
    if os.path.exists(other) and os.path.exists(otherf):
        o = pd.read_csv(other)
        o = o[o['input'] == 'stack']
        print("\n=========== FOR COMPARISON: the 3-channel stack (final_train.py), same people and folds ===========")
        print(o.to_string(index=False))
        of = pd.read_csv(otherf)
        cf = pd.DataFrame(rows)
        print("\npaired difference per fold (connectivity minus 3-channel stack, person AUC):")
        for name in ARCHS + ['ensemble']:
            a = cf[cf.model == name].sort_values('fold').person_auc.values
            b = of[(of['input'] == 'stack') & (of.model == name)].sort_values('fold').person_auc.values
            if len(a) == len(b):
                d = a - b
                print(f"  {name:9s} mean {d.mean():+.3f}   per fold {np.round(d, 3).tolist()}")
    print("\n0.5 = guessing. Overlapping intervals / paired differences that change sign = no clear difference.")


if __name__ == '__main__':
    main()
