"""
FIND THE DUPLICATED PEOPLE / RECORDINGS and write a clean people list.  (read-only on your EEG files)

Your diagnostic showed that dataset B's recordings are (nearly all) identical copies of recordings in dataset A.
This script finds exactly which ones and writes:

   Drive/EEG_Pipeline_Project/dedup_people.csv    one row per matched pair of people (who = who, labels agree?)
   Drive/EEG_Pipeline_Project/dedup_meta.npz      per clip (same row order as paper_style_epochs.h5):
                                                    person_id   one ID per REAL person (a copy gets the ID of its original)
                                                    keep        False for clips of a duplicate copy (the A copy is kept)

How a pair is accepted (two independent checks, both must pass):
  1. the two people's average EEG profiles (4 bands x 60 channels) are practically identical (distance < EXACT_DIST), and
  2. at least MIN_FRAC of one person's clips have a near-identical clip (correlation > 0.99) in the other person's clips.
"""

import os
import numpy as np
import pandas as pd
import h5py
from scipy.spatial.distance import cdist

# ============================== CONFIG ==============================
DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
EPOCH_H5 = os.path.join(DRIVE_BASE, 'paper_style_epochs.h5')
META = os.path.join(DRIVE_BASE, 'vfr_channels', 'meta.npz')
OUT_CSV = os.path.join(DRIVE_BASE, 'dedup_people.csv')
OUT_META = os.path.join(DRIVE_BASE, 'dedup_meta.npz')
REF_CHANNEL = 'CP5'          # raw channel used for the clip-by-clip confirmation
EXACT_DIST = 0.5             # profile distance below which two people are candidate duplicates (typical gap is ~8)
CORR_MIN = 0.99
MIN_FRAC = 0.9
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30)}
# ====================================================================


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def read_features(h5_path, ref_name):
    with h5py.File(h5_path, 'r') as f:
        names = [_s(c) for c in f['channels'][:]]
        ri = names.index(ref_name)
        n, C, T = f['X'].shape
        sfreq = float(f.attrs.get('sfreq', 128.0))
        freqs = np.fft.rfftfreq(T, 1.0 / sfreq)
        win = np.hanning(T).astype(np.float32)
        masks = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS.values()]
        bp = np.empty((n, C, len(BANDS)), dtype=np.float32)
        raw = np.empty((n, T), dtype=np.float32)
        for s in range(0, n, 250):
            blk = f['X'][s:s + 250].astype(np.float32)
            raw[s:s + 250] = blk[:, ri, :]
            P = np.abs(np.fft.rfft(blk * win, axis=2)) ** 2
            for b, m in enumerate(masks):
                bp[s:s + 250, :, b] = np.log10(P[:, :, m].mean(axis=2) + 1e-12)
    return bp, raw


def zrows(M):
    return (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)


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
    y, ds, subj = m['y'].astype(int), m['dataset'], m['subject']
    grp = np.array([f"{d}|{s}" for d, s in zip(ds, subj)])
    print("Reading the EEG file once ...")
    bp, raw = read_features(EPOCH_H5, REF_CHANNEL)
    assert len(bp) == len(y), "EEG file and meta.npz have different numbers of clips"

    prof = pd.DataFrame(bp.reshape(len(bp), -1)).groupby(grp).mean()
    P = ((prof - prof.mean()) / (prof.std() + 1e-9)).values
    ids = list(prof.index)
    D = cdist(P, P)
    np.fill_diagonal(D, np.inf)
    ia, ja = np.where(np.triu(D < EXACT_DIST, 1))
    print(f"{len(ids)} people; candidate duplicate pairs by profile: {len(ia)}")

    where = {g: np.where(grp == g)[0] for g in ids}
    ylab = {g: int(y[where[g][0]]) for g in ids}
    rows, parent = [], {g: g for g in ids}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]; g = parent[g]
        return g

    for i, j in zip(ia, ja):
        gi, gj = ids[i], ids[j]
        Zi, Zj = zrows(raw[where[gi]]), zrows(raw[where[gj]])
        C = Zi @ Zj.T / Zi.shape[1]
        frac_i = float((C.max(axis=1) > CORR_MIN).mean())
        frac_j = float((C.max(axis=0) > CORR_MIN).mean())
        ok = max(frac_i, frac_j) >= MIN_FRAC
        rows.append({'person_1': gi, 'person_2': gj, 'profile_dist': round(float(D[i, j]), 4),
                     'frac_clips_identical': round(max(frac_i, frac_j), 3), 'accepted': ok,
                     'label_1': ylab[gi], 'label_2': ylab[gj], 'labels_agree': ylab[gi] == ylab[gj]})
    res = pd.DataFrame(rows)

    # keep the copy that lives in the dataset with more people (A); inside one dataset keep the first by name
    n_people = {d: len({g for g in ids if g.split('|')[0] == d}) for d in set(ds)}
    rank = lambda g: (-n_people[g.split('|')[0]], g)
    if len(res):
        for _, r in res[res.accepted].iterrows():
            a, b = sorted([r.person_1, r.person_2], key=rank)
            parent[find(b)] = find(a)

    person_id = np.array([find(g) for g in grp])
    keep = np.array([grp[i] == find(grp[i]) for i in range(len(grp))])
    res.to_csv(OUT_CSV, index=False)
    np.savez(OUT_META + '.tmp.npz', person_id=person_id, keep=keep)
    os.replace(OUT_META + '.tmp.npz', OUT_META)

    acc = res[res.accepted] if len(res) else res
    print("\n=========== RESULT ===========")
    print(f"accepted duplicate pairs: {len(acc)}   (rejected candidates: {len(res) - len(acc)})")
    if len(acc):
        print(f"  pairs whose labels agree: {int(acc.labels_agree.sum())} of {len(acc)}")
        cross = acc[[(a.split('|')[0] != b.split('|')[0]) for a, b in zip(acc.person_1, acc.person_2)]]
        print(f"  pairs between datasets: {len(cross)};  pairs inside one dataset: {len(acc) - len(cross)}")
    print(f"people before: {len(ids)}   real (unique) people: {len(set(person_id))}")
    real = pd.DataFrame({'p': person_id, 'd': ds, 'y': y}).groupby('p').first()
    print(f"unique people PD {int((real.y == 1).sum())} / control {int((real.y == 0).sum())}")
    for d in sorted(set(ds)):
        ppl = {g for g in ids if g.split('|')[0] == d}
        only = [g for g in ppl if find(g) == g]
        print(f"  dataset {d}: {len(ppl)} listed, {len(only)} are the original (not a copy)")
    print(f"clips kept: {int(keep.sum())} of {len(keep)}")
    print(f"\nSaved {OUT_CSV}\nSaved {OUT_META}")
    print("The pairs table (first rows):")
    print(res.head(10).to_string(index=False) if len(res) else "no pairs")


if __name__ == '__main__':
    main()
