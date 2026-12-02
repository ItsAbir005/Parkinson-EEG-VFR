"""
STAGE 2 - Turn the epochs from stage 1 into the paper's features:
  WNVG-Max graph signal  ->  windowed graph Fourier transform (WGFT)  ->  VFR image (64 x 64)

Per epoch and channel (paper Sec. III-B / III-C):
  1. split the 1280-sample epoch into 64 segments of 20 samples, max-pool each -> z (64,)
  2. weighted natural visibility graph (WNVG) on z -> weighted adjacency W
  3. combinatorial Laplacian L = D - W, eigen-decomposition L = U diag(lambda) U^T
  4. WGFT:  S(m, i) = sum_n z[n] g_m[n] u_i[n]   with an exponential window kernel
  5. VFR = |S|^2 shown as vertices (x) by graph-frequency (y)

Output (OUT_VFR_H5):
  VFR      (N_epochs, n_channels, 64, 64) float32   [axis 2 = frequency index, axis 3 = vertex]
  y, subject, session, dataset, epoch_idx  (copied from stage 1)
  channels (n_channels,) names
"""

import os
import shutil
import numpy as np
import h5py

DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
IN_H5 = os.path.join(DRIVE_BASE, 'paper_style_epochs.h5')
OUT_VFR_H5 = os.path.join(DRIVE_BASE, 'paper_style_vfr.h5')

# Paper's top channels (UNM: TP8, PO8, P6, TP9, P8 / UI: TP8, PO8, P6, CP5, P4).
# Use None for all channels (WARNING: 62 x 16 KB per epoch = very large).
SELECT_CHANNELS = ['TP8', 'PO8', 'P6', 'TP9', 'P8', 'CP5', 'P4']

N_NODES = 64            # paper: 64 segments x 20 samples
POOL = 'max'            # WNVG-Max
KERNEL_TAU = 3.0        # exponential window kernel exp(-tau * lambda / lambda_max)
AMP_NORM = 'zscore'     # amplitude scaling before computing edge distances ('zscore' or 'none')
BLOCK = 256
LOCAL_DIR = '/content/_work_vfr'   # build on fast local disk, copy to Drive only when finished


def pool_epoch(x, n_nodes=N_NODES, how=POOL):
    seg = x.reshape(n_nodes, -1)
    if how == 'max':
        return seg.max(axis=1)
    if how == 'min':
        return seg.min(axis=1)
    return seg.mean(axis=1)


def nvg_adjacency(x):
    """Natural visibility graph (Lacasa 2008), O(n^2) via running-max of slopes."""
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


def wnvg_weights(z):
    """Weighted NVG: edge weight = exp(-Euclidean distance between (t_i,z_i) and (t_j,z_j)).
    NOTE: the paper writes w = exp(d_ij) but calls it a *decreasing* function of d, so exp(-d) is used."""
    zz = (z - z.mean()) / (z.std() + 1e-12) if AMP_NORM == 'zscore' else z
    t = np.arange(len(z), dtype=np.float64)
    A = nvg_adjacency(zz)
    d = np.sqrt((zz[:, None] - zz[None, :]) ** 2 + (t[:, None] - t[None, :]) ** 2)
    return np.where(A, np.exp(-d), 0.0)


def vfr_from_signal(z, tau=KERNEL_TAU):
    """z: (N,) graph signal (pooled amplitudes). Returns |WGFT|^2 as (freq, vertex)."""
    N = len(z)
    W = wnvg_weights(z)
    L = np.diag(W.sum(axis=1)) - W
    lam, U = np.linalg.eigh(L)
    g_hat = np.exp(-tau * lam / (lam[-1] + 1e-12))           # exponential kernel on the spectrum
    G = np.sqrt(N) * (U * g_hat) @ U.T                       # row m = window centered on vertex m
    S = (G * z[None, :]) @ U                                 # S[m, i]
    return (S ** 2).T.astype(np.float32)                     # (freq i, vertex m)


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def main():
    if not os.path.ismount('/content/drive'):
        try:
            from google.colab import drive
            drive.mount('/content/drive')
        except Exception as e:
            print(f"Could not mount Drive automatically: {e}")
    if not os.path.exists(IN_H5):
        raise RuntimeError(f"{IN_H5} not found. Is Google Drive mounted and has stage 1 finished?")
    os.makedirs(LOCAL_DIR, exist_ok=True)
    local_in = os.path.join(LOCAL_DIR, 'epochs_in.h5')
    local_out = os.path.join(LOCAL_DIR, 'vfr_out.h5')
    print("Copying stage-1 file to local disk ...")
    shutil.copyfile(IN_H5, local_in)
    with h5py.File(local_in, 'r') as fin:
        channels = [_s(c) for c in fin['channels'][:]]
        if SELECT_CHANNELS is None:
            sel = list(range(len(channels)))
        else:
            missing = [c for c in SELECT_CHANNELS if c not in channels]
            if missing:
                print(f"WARNING: channels not found and ignored: {missing}")
            sel = [channels.index(c) for c in SELECT_CHANNELS if c in channels]
        sel_names = [channels[i] for i in sel]
        n = fin['X'].shape[0]
        print(f"{n} epochs, using channels {sel_names}")

        with h5py.File(local_out, 'w') as fout:
            dv = fout.create_dataset('VFR', shape=(n, len(sel), N_NODES, N_NODES), dtype='float32',
                                     chunks=(1, len(sel), N_NODES, N_NODES),
                                     compression='gzip', compression_opts=1)
            for name in ['y', 'epoch_idx', 'subject', 'session', 'dataset']:
                fout.create_dataset(name, data=fin[name][:])
            fout.create_dataset('channels', data=np.array(sel_names, dtype=object),
                                dtype=h5py.string_dtype())
            for s in range(0, n, BLOCK):
                e = min(s + BLOCK, n)
                Xb = fin['X'][s:e][:, sel, :]                          # (b, C, 1280)
                out = np.empty((e - s, len(sel), N_NODES, N_NODES), dtype=np.float32)
                for i in range(e - s):
                    for c in range(len(sel)):
                        out[i, c] = vfr_from_signal(pool_epoch(Xb[i, c]))
                dv[s:e] = out
                print(f"  {e}/{n}")
        y = fin['y'][:]
        subj = np.array([_s(x) for x in fin['subject'][:]])
    shutil.copyfile(local_out, OUT_VFR_H5 + '.part')
    os.replace(OUT_VFR_H5 + '.part', OUT_VFR_H5)
    os.remove(local_in); os.remove(local_out)
    print(f"Saved {OUT_VFR_H5}")
    print(f"Epochs: {n} | PD: {int(y.sum())} | HC: {int((1 - y).sum())} | subjects: {len(set(subj))}")


if __name__ == '__main__':
    main()
