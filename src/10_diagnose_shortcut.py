"""
DIAGNOSE THE PERFECT CROSS-DATASET SCORE  (read-only: nothing in your files is changed)

Why: trained on dataset A, tested on dataset B, the pictures of ONE channel gave person AUC 1.000.
Yet inside dataset A alone, every channel scores only 0.5 - 0.63. Both cannot be true for real PD signal,
so this script looks for the three usual causes:

  1. CLASS BALANCE      how many PD / control people are in each dataset (a model can score by guessing the dataset)
  2. DUPLICATES         does the same person / same recording appear in A and B?
                        (a) same subject IDs, (b) near-identical raw clips, (c) near-identical whole-person EEG profiles
  3. GROUP ARTIFACTS    does the signal size or flat-line rate differ between PD and control inside a dataset?

Output: printed tables + Drive/EEG_Pipeline_Project/data_inspection/diagnose_shortcut.png
"""

import os
import numpy as np
import pandas as pd
import h5py

# ============================== CONFIG ==============================
DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
EPOCH_H5 = os.path.join(DRIVE_BASE, 'paper_style_epochs.h5')
META = os.path.join(DRIVE_BASE, 'vfr_channels', 'meta.npz')
OUT_DIR = os.path.join(DRIVE_BASE, 'data_inspection')
SHOW_CH = ['CP5', 'FT10', 'AF3']        # the channels selected in step B-2
N_RAW_CHECK = 400                       # how many B clips to compare against all A clips
FLAT_UV = 0.5                           # a clip whose std is below this (in uV) counts as flat
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30)}
SEED = 0
# ====================================================================


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def split_datasets(dataset, group):
    u = sorted(set(dataset))
    if 'A' in u and 'B' in u:
        return 'A', 'B'
    cnt = {d: len(set(group[dataset == d])) for d in u}
    big = max(cnt, key=cnt.get)
    return big, [d for d in u if d != big][0]


def features(h5_path, show_idx, ref_idx):
    """per clip: log band power (n,60,4), std in uV (n,60), raw signal of the reference channels."""
    with h5py.File(h5_path, 'r') as f:
        n, C, T = f['X'].shape
        sfreq = float(f.attrs.get('sfreq', 128.0))
        freqs = np.fft.rfftfreq(T, 1.0 / sfreq)
        win = np.hanning(T).astype(np.float32)
        masks = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS.values()]
        bp = np.empty((n, C, len(BANDS)), dtype=np.float32)
        sd = np.empty((n, C), dtype=np.float32)
        raw = np.empty((n, len(ref_idx), T), dtype=np.float32)
        for s in range(0, n, 250):
            blk = f['X'][s:s + 250].astype(np.float32)
            sd[s:s + 250] = blk.std(axis=2)
            raw[s:s + 250] = blk[:, ref_idx, :]
            P = np.abs(np.fft.rfft(blk * win, axis=2)) ** 2
            for b, m in enumerate(masks):
                bp[s:s + 250, :, b] = np.log10(P[:, :, m].mean(axis=2) + 1e-12)
        names = [_s(c) for c in f['channels'][:]]
    return bp, sd, raw, names


def main():
    if not os.path.ismount('/content/drive'):
        try:
            from google.colab import drive
            drive.mount('/content/drive')
        except Exception as e:
            print(f"Could not mount Drive automatically: {e}")
        if not os.path.ismount('/content/drive'):
            raise RuntimeError("Google Drive is not mounted. Mount it and run again.")
    m = np.load(META)
    y, ds, subj, ses = m['y'].astype(int), m['dataset'], m['subject'], m['session']
    grp = np.array([f"{d}|{s}" for d, s in zip(ds, subj)])
    A, B = split_datasets(ds, grp)
    label = {0: 'control', 1: 'PD'}

    # ---------------------------------------------------------- 1. class balance
    print("=" * 70)
    print("1. CLASS BALANCE  (people)")
    ppl = pd.DataFrame({'g': grp, 'ds': ds, 'y': y}).groupby('g').first()
    tab = pd.crosstab(ppl.ds, ppl.y.map(label))
    tab['PD share'] = (tab['PD'] / tab.sum(axis=1)).round(3)
    print(tab.to_string())
    print("If the PD share differs a lot between A and B, a model that only recognises the dataset "
          "can already look good in the mixed cross-validation.")

    # ---------------------------------------------------------- 2a. same subject ids
    print("\n" + "=" * 70)
    print("2a. DUPLICATES: same subject ID in both datasets?")
    sa, sb = set(subj[ds == A]), set(subj[ds == B])
    both = sorted(sa & sb)
    print(f"IDs in {A}: {len(sa)}, in {B}: {len(sb)}, in both: {len(both)}  (IDs like sub-01 can repeat by chance; "
          "the signal checks below decide)")

    # ---------------------------------------------------------- features
    with h5py.File(EPOCH_H5, 'r') as f:
        names = [_s(c) for c in f['channels'][:]]
    show = [c for c in SHOW_CH if c in names]
    ref = [names.index(c) for c in show[:2]] or [0]
    print("\nReading the EEG file once (band power, signal size) ...")
    bp, sd, raw, names = features(EPOCH_H5, [names.index(c) for c in show], ref)
    assert len(bp) == len(y), "EEG file and meta.npz have different numbers of clips"
    rng = np.random.default_rng(SEED)

    # ---------------------------------------------------------- 2b. near-identical raw clips
    print("\n" + "=" * 70)
    print(f"2b. DUPLICATES: are any {B} clips almost identical to a {A} clip? (raw signal, channel {names[ref[0]]})")
    ia, ib = np.where(ds == A)[0], np.where(ds == B)[0]
    pick = rng.choice(ib, size=min(N_RAW_CHECK, len(ib)), replace=False)
    z = lambda M: (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)
    Az, Bz = z(raw[ia, 0]), z(raw[pick, 0])
    mx = (Bz @ Az.T / Az.shape[1]).max(axis=1)
    print(f"best match correlation per {B} clip: median {np.median(mx):.3f}, 95th pct {np.percentile(mx, 95):.3f}, "
          f"max {mx.max():.3f}")
    print(f"clips with a match above 0.99: {(mx > 0.99).sum()} of {len(mx)}   (random different people are near 0.3 or less)")

    # ---------------------------------------------------------- 2c. whole-person profiles
    print("\n" + "=" * 70)
    print("2c. DUPLICATES: does a person in B look like the SAME person in A? (average EEG profile of each person)")
    prof = pd.DataFrame(bp.reshape(len(bp), -1)).groupby(grp).mean()
    P = ((prof - prof.mean()) / (prof.std() + 1e-9)).values
    gid = prof.index.values
    isA = np.array([g.startswith(f"{A}|") for g in gid]); isB = ~isA
    from scipy.spatial.distance import cdist
    D = cdist(P, P)
    DAA = D[np.ix_(isA, isA)].copy(); np.fill_diagonal(DAA, np.inf)
    nn_AA = DAA.min(axis=1)
    nn_BA = D[np.ix_(isB, isA)].min(axis=1)
    DBB = D[np.ix_(isB, isB)].copy(); np.fill_diagonal(DBB, np.inf)
    nn_BB = DBB.min(axis=1)
    print(f"nearest-neighbour distance  {A}->{A}: median {np.median(nn_AA):.1f}   {B}->{B}: median {np.median(nn_BB):.1f}   "
          f"{B}->{A}: median {np.median(nn_BA):.1f}")
    thr = np.percentile(nn_AA, 5)
    print(f"{B} people closer to some {A} person than 95% of {A} people are to their closest {A} neighbour: "
          f"{(nn_BA < thr).sum()} of {len(nn_BA)}")
    print("If {B}->{A} is about as large as {A}->{A}, the people are different (good). If it is far smaller, or many "
          "people are far below the threshold, the same people / recordings are in both datasets (a leak).".format(A=A, B=B))

    # ---------------------------------------------------------- 3. group artifacts
    print("\n" + "=" * 70)
    print("3. GROUP DIFFERENCES: signal size and flat clips, per dataset and group")
    rows = []
    for d in (A, B):
        for yy in (0, 1):
            sel = (ds == d) & (y == yy)
            if not sel.any():
                continue
            r = {'dataset': d, 'group': label[yy], 'clips': int(sel.sum()), 'people': len(set(grp[sel]))}
            for c in show:
                v = sd[sel, names.index(c)]
                r[f'{c} std median(uV)'] = round(float(np.median(v)), 2)
                r[f'{c} flat %'] = round(100 * float((v < FLAT_UV).mean()), 1)
            rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    print("A shortcut looks like: the same direction of difference (for example PD clips systematically smaller or "
          "flatter) in BOTH datasets, or one group with many flat clips.")

    try:
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, len(show), figsize=(4.2 * len(show), 4), squeeze=False)
        for ax, c in zip(axs[0], show):
            data, labs = [], []
            for d in (A, B):
                for yy in (0, 1):
                    sel = (ds == d) & (y == yy)
                    if sel.any():
                        data.append(np.log10(sd[sel, names.index(c)] + 1e-3)); labs.append(f"{d}\n{label[yy]}")
            ax.boxplot(data, showfliers=False); ax.set_xticklabels(labs)
            ax.set_title(f"{c}: log10 signal std"); ax.set_ylabel('log10 uV')
        fig.tight_layout(); os.makedirs(OUT_DIR, exist_ok=True)
        fig.savefig(os.path.join(OUT_DIR, 'diagnose_shortcut.png'), dpi=130); plt.show()
    except Exception as e:
        print("figure skipped:", e)


if __name__ == '__main__':
    main()
