"""
LOOK AT THE DATA before training. Run in Colab (no GPU needed). Figures are shown in the notebook
and also saved to Drive/EEG_Pipeline_Project/data_inspection/.

What you get:
  0. Tables: counts per dataset / group / session, epochs per person, NaN and extreme-amplitude checks
  1. Raw EEG: example 10 s windows for PD and healthy people
  2. Power spectrum (PSD): average per dataset and group  -> do the two labs look alike?
  3. VFR images: example PD vs healthy images, plus the average image and their difference
  4. Quick check with a SIMPLE model (no deep learning): how well can simple features tell
       - PD from healthy (all data, inside A only, inside B only)
       - dataset A from dataset B  (if this is high, a deep model can 'cheat' by recognising the lab)
     evaluated with person-wise cross-validation.
"""

import os
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
EPOCH_H5 = os.path.join(DRIVE_BASE, 'paper_style_epochs.h5')
VFR_H5 = os.path.join(DRIVE_BASE, 'paper_style_vfr.h5')
OUT_DIR = os.path.join(DRIVE_BASE, 'data_inspection')
SHOW_CHANNEL = 'TP8'
SEED = 0
FS = 128.0

PD_COLOR, HC_COLOR = '#2a78d6', '#eda100'


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, name), dpi=130, bbox_inches='tight')
    plt.show()


def load_meta(h5):
    with h5py.File(h5, 'r') as f:
        return pd.DataFrame({'y': f['y'][:].astype(int),
                             'subject': [_s(v) for v in f['subject'][:]],
                             'session': [_s(v) for v in f['session'][:]],
                             'dataset': [_s(v) for v in f['dataset'][:]]})


def section(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ------------------------------------------------------------------ 0. tables
def tables(meta, X_epochs_getter):
    section("0. COUNTS AND SANITY CHECKS")
    meta = meta.assign(group=np.where(meta.y == 1, 'PD', 'Control'))
    people = meta.drop_duplicates('subject')
    print("People per dataset and group:")
    print(pd.crosstab(people.dataset, people.group).to_string())
    print("\nEpochs per dataset and group:")
    print(pd.crosstab(meta.dataset, meta.group).to_string())
    print("\nEpochs per session (dataset A has several sessions per person):")
    print(pd.crosstab(meta.session, meta.dataset).to_string())
    per = meta.groupby('subject').size()
    print(f"\nEpochs per person: min {per.min()}, median {int(per.median())}, max {per.max()}")
    print("   (people with many epochs weigh more in training; the subject-level score averages them out)")
    mixed = meta.groupby('subject').y.nunique()
    print(f"People with conflicting labels: {int((mixed > 1).sum())}  (must be 0)")

    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(meta), size=min(1500, len(meta)), replace=False))
    Xs = X_epochs_getter(idx)                      # (n, C, 1280) in microvolts
    print(f"\nChecked {len(idx)} random epochs: NaN/Inf = {int((~np.isfinite(Xs)).sum())}")
    peak = np.abs(Xs).max(axis=(1, 2))
    print(f"Peak amplitude per epoch (uV): median {np.median(peak):.0f}, 95th pct {np.percentile(peak, 95):.0f}, "
          f"max {peak.max():.0f}")
    print(f"Epochs with a peak above 300 uV (likely artifacts): {int((peak > 300).sum())} "
          f"({100 * np.mean(peak > 300):.1f}%)")
    print(f"Flat epochs (almost no signal): {int((Xs.std(axis=2).mean(axis=1) < 0.1).sum())}")


# ------------------------------------------------------------------ 1. raw EEG
def plot_raw(meta, h5, channels):
    section("1. RAW EEG EXAMPLES")
    rng = np.random.default_rng(SEED)
    ci = channels.index(SHOW_CHANNEL) if SHOW_CHANNEL in channels else 0
    picks = []
    for ds in ['A', 'B']:
        for lab in [1, 0]:
            c = np.where((meta.dataset == ds) & (meta.y == lab))[0]
            if len(c):
                picks += [(ds, lab, int(rng.choice(c)))]
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 1.9 * len(picks)), sharex=True)
    axes = np.atleast_1d(axes)
    t = np.arange(1280) / FS
    with h5py.File(h5, 'r') as f:
        for ax, (ds, lab, i) in zip(axes, picks):
            ax.plot(t, f['X'][i, ci], color=PD_COLOR if lab else HC_COLOR, lw=0.8)
            ax.set_ylabel('uV')
            ax.set_title(f"dataset {ds} - {'PD' if lab else 'Control'} - {meta.subject[i]} - {channels[ci]}",
                         fontsize=10, loc='left')
    axes[-1].set_xlabel('seconds')
    fig.tight_layout()
    save(fig, '1_raw_examples.png')
    print("Look for: a wiggly signal of about +-20-50 uV, no huge spikes, no flat lines.")


# ------------------------------------------------------------------ 2. PSD
def plot_psd(meta, h5, channels):
    section("2. POWER SPECTRUM (how much energy at each frequency)")
    rng = np.random.default_rng(SEED)
    ci = channels.index(SHOW_CHANNEL) if SHOW_CHANNEL in channels else 0
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    with h5py.File(h5, 'r') as f:
        for ax, ds in zip(axes, ['A', 'B']):
            for lab, col, name in [(1, PD_COLOR, 'PD'), (0, HC_COLOR, 'Control')]:
                c = np.where((meta.dataset == ds) & (meta.y == lab))[0]
                if not len(c):
                    continue
                idx = np.sort(rng.choice(c, size=min(300, len(c)), replace=False))
                x = f['X'][idx.tolist(), ci, :]
                fr, p = welch(x, fs=FS, nperseg=256, axis=-1)
                ax.semilogy(fr, p.mean(0), color=col, label=f"{name} (n={len(idx)})")
            ax.set_title(f"dataset {ds} - {channels[ci]}")
            ax.set_xlabel('Hz'); ax.set_xlim(0, 45); ax.legend()
    axes[0].set_ylabel('power (uV^2/Hz)')
    fig.tight_layout()
    save(fig, '2_psd.png')
    print("Look for: the same overall shape in A and B (a bump near 8-12 Hz is the alpha rhythm).")
    print("If A and B look very different, the model can learn 'which lab' instead of 'PD'.")


# ------------------------------------------------------------------ 3. VFR images
def plot_vfr(meta, vfr_h5, channels):
    section("3. VFR IMAGES (what the neural network will actually see)")
    rng = np.random.default_rng(SEED)
    ci = channels.index(SHOW_CHANNEL) if SHOW_CHANNEL in channels else 0
    with h5py.File(vfr_h5, 'r') as f:
        def get(idx):
            return np.log1p(f['VFR'][np.sort(idx).tolist(), ci])
        pd_i = rng.choice(np.where(meta.y == 1)[0], 4, replace=False)
        hc_i = rng.choice(np.where(meta.y == 0)[0], 4, replace=False)
        ex_pd, ex_hc = get(pd_i), get(hc_i)
        means = {}
        for ds in ['A', 'B']:
            for lab in [1, 0]:
                c = np.where((meta.dataset == ds) & (meta.y == lab))[0]
                if len(c):
                    sel = rng.choice(c, size=min(400, len(c)), replace=False)
                    means[(ds, lab)] = get(sel).mean(0)
    vmax = np.percentile(np.concatenate([ex_pd, ex_hc]), 99)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    for r, (arr, name) in enumerate([(ex_pd, 'PD'), (ex_hc, 'Control')]):
        for k in range(4):
            axes[r, k].imshow(arr[k], origin='lower', cmap='viridis', vmin=0, vmax=vmax)
            axes[r, k].set_title(f"{name} example {k + 1}", fontsize=10)
            axes[r, k].set_xticks([]); axes[r, k].set_yticks([])
    axes[0, 0].set_ylabel('graph frequency'); axes[1, 0].set_ylabel('graph frequency')
    fig.suptitle(f"VFR images, channel {channels[ci]} (x = vertex/time segment, y = graph frequency)")
    fig.tight_layout()
    save(fig, '3a_vfr_examples.png')

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.8))
    for r, ds in enumerate(['A', 'B']):
        if (ds, 1) in means and (ds, 0) in means:
            m1, m0 = means[(ds, 1)], means[(ds, 0)]
            lim = max(np.abs(m1 - m0).max(), 1e-6)
            axes[r, 0].imshow(m1, origin='lower', cmap='viridis'); axes[r, 0].set_title(f"{ds}: average PD")
            axes[r, 1].imshow(m0, origin='lower', cmap='viridis'); axes[r, 1].set_title(f"{ds}: average Control")
            im = axes[r, 2].imshow(m1 - m0, origin='lower', cmap='RdBu_r', vmin=-lim, vmax=lim)
            axes[r, 2].set_title(f"{ds}: PD minus Control")
            fig.colorbar(im, ax=axes[r, 2], fraction=0.046)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    save(fig, '3b_vfr_means.png')
    print("Look for: images that are not blank or identical; a PD-minus-Control map that is not pure noise,")
    print("and (ideally) a similar pattern in A and B. Differences are usually subtle, not obvious by eye.")


# ------------------------------------------------------------------ 4. simple-model check
def simple_features(vfr_h5):
    with h5py.File(vfr_h5, 'r') as f:
        n, C = f['VFR'].shape[:2]
        feats = np.empty((n, C * 64), dtype=np.float32)
        for s in range(0, n, 512):
            blk = np.log1p(f['VFR'][s:s + 512])                  # (b, C, freq, vertex)
            feats[s:s + 512] = blk.mean(axis=3).reshape(len(blk), -1)   # average over vertices
    return feats


def cv_auc(F, y, groups, subjects_mask=None, n_splits=5):
    if subjects_mask is not None:
        F, y, groups = F[subjects_mask], y[subjects_mask], groups[subjects_mask]
    if len(set(y)) < 2:
        return float('nan'), float('nan')
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    p = np.zeros(len(y))
    for tr, te in sgkf.split(F, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500, class_weight='balanced'))
        m.fit(F[tr], y[tr])
        p[te] = m.predict_proba(F[te])[:, 1]
    return roc_auc_score(y, p), balanced_accuracy_score(y, (p >= 0.5).astype(int))


def simple_check(meta, vfr_h5):
    section("4. QUICK CHECK WITH A SIMPLE MODEL (logistic regression, split by person)")
    F = simple_features(vfr_h5)
    y = meta.y.values
    g = meta.subject.values
    is_a = (meta.dataset == 'A').values
    rows = []
    for name, target, mask in [('PD vs Control (all data)', y, None),
                               ('PD vs Control (dataset A only)', y, is_a),
                               ('PD vs Control (dataset B only)', y, ~is_a),
                               ('Dataset A vs B  (lab detector)', is_a.astype(int), None)]:
        auc, bal = cv_auc(F, target, g, mask)
        rows.append({'task': name, 'AUC': round(auc, 3), 'balanced acc': round(bal, 3)})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(os.path.join(OUT_DIR, '4_simple_check.csv'), index=False)
    print("\nHow to read it (0.5 = coin flip, 1.0 = perfect):")
    print(" - PD vs Control clearly above 0.5  -> there IS signal in these images.")
    print(" - Dataset A vs B close to 1.0      -> the labs are easy to tell apart, so a deep model could")
    print("                                       learn the lab. Then trust only the A->B / B->A tests.")
    print(" - PD vs Control near 0.5 everywhere -> weak signal; do not expect a high deep-model score.")


def main():
    if not os.path.ismount('/content/drive'):
        try:
            from google.colab import drive
            drive.mount('/content/drive')
        except Exception as e:
            print(f"Could not mount Drive automatically: {e}")
        if not os.path.ismount('/content/drive'):
            raise RuntimeError("Google Drive is not mounted. Mount it and run again.")
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = load_meta(EPOCH_H5)
    with h5py.File(EPOCH_H5, 'r') as f:
        channels = [_s(c) for c in f['channels'][:]]
    with h5py.File(VFR_H5, 'r') as f:
        vch = [_s(c) for c in f['channels'][:]]
    vmeta = load_meta(VFR_H5)
    assert len(meta) == len(vmeta) and (meta.subject.values == vmeta.subject.values).all(), \
        "epoch file and VFR file do not match - rerun stage 2"

    def getter(idx):
        with h5py.File(EPOCH_H5, 'r') as f:
            return f['X'][idx.tolist()]

    tables(meta, getter)
    plot_raw(meta, EPOCH_H5, channels)
    plot_psd(meta, EPOCH_H5, channels)
    plot_vfr(vmeta, VFR_H5, vch)
    simple_check(vmeta, VFR_H5)
    print(f"\nFigures saved in {OUT_DIR}")


if __name__ == '__main__':
    main()
