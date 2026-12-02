"""
CONNECTIVITY VFR:  ALL 60 CHANNELS CONNECTED INTO ONE GRAPH  ->  ONE 60 x 60 PICTURE PER CLIP

For every 10 s clip (60 channels x 1280 numbers):
  1. DOTS    the 60 channels (electrodes) are the nodes of ONE graph
  2. LINES   link strength between two channels = |correlation| of their signals in this clip
  3. NUMBERS (graph signal) one number per channel, chosen by SIGNALS below:
               'delta' 'theta' 'alpha' 'beta'   log band power of that channel (the paper links PD to delta changes)
               'logstd'                         log signal size of that channel
               'wnvg_deg'                       average link strength of that channel's own WNVG-Max visibility graph
                                                (this is where the best visibility-graph model enters the picture)
     The 60 numbers are standardised across channels inside the clip (the picture shows the PATTERN over the scalp).
  4. the same windowed graph Fourier transform as before (spectral exponential window exp(-3 * lambda/lambda_max)),
     because channels have no time order, so the paper's "nodes in a row" window cannot be used.
  -> |S|^2, 60 x 60, shown as log(1 + |S|^2):   x = channel (vertex), y = graph frequency.

Output: Drive/EEG_Pipeline_Project/vfr_conn/vfr_conn_<signal>.h5   VFR (n_clips, 60, 60) float16, same row order as the EEG file.
Fast: a few minutes. Safe: built locally, copied to Drive under a temporary name, checked, renamed. Resumable.
The EEG file is only READ.
"""

import os
import time
import shutil
import numpy as np
import h5py

# ============================== CONFIG ==============================
DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
EPOCH_H5 = os.path.join(DRIVE_BASE, 'paper_style_epochs.h5')
OUT_DIR = os.path.join(DRIVE_BASE, 'vfr_conn')
LOCAL_DIR = '/content/_work_conn'
SIGNALS = ['delta', 'alpha', 'wnvg_deg']     # signals used for the reported run; files are built one per name
KEEP_TOP = None                           # None = all links; or e.g. 10 = keep each channel's 10 strongest links only
MIN_LINK = 0.0                            # links weaker than this are removed
KERNEL_TAU = 3.0
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30)}
N_NODES_VG = 64                           # only for 'wnvg_deg': 64 pieces of 20 samples, max-pooled (as in step B-1)
BLOCK = 250
# ====================================================================


def nvg_adjacency(x):
    n = len(x)
    A = np.zeros((n, n), dtype=bool)
    for a in range(n - 1):
        s = (x[a + 1:] - x[a]) / np.arange(1, n - a)
        cm = np.maximum.accumulate(s)
        vis = np.empty(n - a - 1, dtype=bool)
        vis[0] = True
        vis[1:] = s[1:] > cm[:-1]
        A[a, a + 1:] = vis
    return A | A.T


def wnvg_mean_degree(x_1280):
    z = x_1280.reshape(N_NODES_VG, -1).max(1)
    zz = (z - z.mean()) / (z.std() + 1e-12)
    t = np.arange(len(z), dtype=np.float64)
    d = np.sqrt((zz[:, None] - zz[None, :]) ** 2 + (t[:, None] - t[None, :]) ** 2)
    return np.where(nvg_adjacency(zz), np.exp(-d), 0.0).sum() / len(z)


def vfr_from_graph(z, W, tau=KERNEL_TAU):
    N = len(z)
    L = np.diag(W.sum(axis=1)) - W
    lam, U = np.linalg.eigh(L)
    g_hat = np.exp(-tau * lam / (lam[-1] + 1e-12))
    G = np.sqrt(N) * (U * g_hat) @ U.T
    S = (G * z[None, :]) @ U
    return (S ** 2).T


def link_matrix(blk):
    """(b, C, T) -> (b, C, C) link strengths |correlation|, zero diagonal."""
    Z = blk - blk.mean(axis=2, keepdims=True)
    Z = Z / (Z.std(axis=2, keepdims=True) + 1e-9)
    W = np.abs(np.matmul(Z, Z.transpose(0, 2, 1)) / blk.shape[2])
    C = W.shape[1]
    W[:, np.arange(C), np.arange(C)] = 0.0
    if KEEP_TOP:
        k = min(KEEP_TOP, C - 1)
        thr = -np.partition(-W, k - 1, axis=2)[:, :, k - 1:k]      # k-th largest per row
        W = np.where(W >= thr, W, 0.0)
        W = np.maximum(W, W.transpose(0, 2, 1))
    if MIN_LINK:
        W = np.where(W >= MIN_LINK, W, 0.0)
    return W


def node_signal(name, blk, freqs, win):
    if name in BANDS:
        lo, hi = BANDS[name]
        P = np.abs(np.fft.rfft(blk * win, axis=2)) ** 2
        v = np.log10(P[:, :, (freqs >= lo) & (freqs < hi)].mean(axis=2) + 1e-12)
    elif name == 'logstd':
        v = np.log10(blk.std(axis=2) + 1e-6)
    elif name == 'wnvg_deg':
        v = np.array([[wnvg_mean_degree(blk[i, c]) for c in range(blk.shape[1])] for i in range(len(blk))])
    else:
        raise ValueError(f"unknown signal '{name}'")
    return (v - v.mean(axis=1, keepdims=True)) / (v.std(axis=1, keepdims=True) + 1e-9)


def out_path(sig):
    return os.path.join(OUT_DIR, f"vfr_conn_{sig}.h5")


def is_valid(path, n, C):
    try:
        with h5py.File(path, 'r') as f:
            return f['VFR'].shape == (n, C, C) and bool(f.attrs.get('complete', False))
    except Exception:
        return False


def save(sig, pics, C):
    n = len(pics)
    os.makedirs(LOCAL_DIR, exist_ok=True)
    local = os.path.join(LOCAL_DIR, f"vfr_conn_{sig}.h5")
    with h5py.File(local, 'w') as f:
        f.create_dataset('VFR', data=pics.astype(np.float16), chunks=(min(64, n), C, C), compression='gzip', compression_opts=1)
        f.attrs['signal'] = sig
        f.attrs['transform'] = 'log1p'
        f.attrs['complete'] = True
    final = out_path(sig)
    for attempt in range(1, 4):
        try:
            shutil.copyfile(local, final + '.part')
            if not is_valid(final + '.part', n, C):
                raise IOError("copy failed verification")
            os.replace(final + '.part', final)
            os.remove(local)
            return
        except Exception as e:
            print(f"      save attempt {attempt} failed ({e}); retrying ...")
            time.sleep(5)
    raise IOError(f"could not save {final}")


def main():
    if not os.path.ismount('/content/drive'):
        try:
            from google.colab import drive
            drive.mount('/content/drive')
        except Exception as e:
            print(f"Could not mount Drive automatically: {e}")
        if not os.path.ismount('/content/drive'):
            raise RuntimeError("Google Drive is not mounted. Mount it and run again.")
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    os.makedirs(OUT_DIR, exist_ok=True)
    with h5py.File(EPOCH_H5, 'r') as f:
        n, C, T = f['X'].shape
        sfreq = float(f.attrs.get('sfreq', 128.0))
        todo = [s for s in SIGNALS if not is_valid(out_path(s), n, C)]
        print(f"{n} clips x {C} channels -> one {C} x {C} picture per clip. Signals to make: {todo or 'none (all done)'}")
        if not todo:
            return
        freqs = np.fft.rfftfreq(T, 1.0 / sfreq)
        win = np.hanning(T).astype(np.float32)
        pics = {s: np.empty((n, C, C), dtype=np.float32) for s in todo}
        t0 = time.time()
        for s0 in range(0, n, BLOCK):
            blk = f['X'][s0:s0 + BLOCK].astype(np.float32)
            W = link_matrix(blk)
            for sig in todo:
                z = node_signal(sig, blk, freqs, win)
                for i in range(len(blk)):
                    pics[sig][s0 + i] = np.log1p(np.maximum(vfr_from_graph(z[i].astype(np.float64), W[i].astype(np.float64)), 0.0))
            if (s0 // BLOCK) % 10 == 0 or s0 + BLOCK >= n:
                print(f"  {min(s0 + BLOCK, n)}/{n} clips ({time.time() - t0:.0f}s)")
    for sig in todo:
        save(sig, pics[sig], C)
        print(f"saved vfr_conn_{sig}.h5")
    print("\nDone. Files in", OUT_DIR)


if __name__ == '__main__':
    main()
