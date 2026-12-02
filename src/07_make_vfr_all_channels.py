"""
STEP B-1:  MAKE THE VFR PICTURES OF ONE MODEL (default WNVG-max) FOR ALL 60 CHANNELS

Input : paper_style_epochs.h5   (only READ)
Output: Drive/EEG_Pipeline_Project/vfr_channels/
            meta.npz                 y, subject, dataset, session, epoch_idx   (same row order as the EEG file)
            vfr_<channel>.h5         one file per channel: VFR (n_clips, 64, 64) float16, already log(1+|S|^2)

One picture per clip per channel = 9451 x 60 = 567,060 pictures. About 26 s per channel -> ~30 min in total,
about 3.3 GB on Drive. Safe: every file is built on Colab's local disk, copied to Drive under a temporary
name, checked, then renamed. If Colab stops, run again: finished channels are skipped.
"""

import os
import time
import shutil
import numpy as np
import h5py

# ============================== CONFIG ==============================
DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
EPOCH_H5 = os.path.join(DRIVE_BASE, 'paper_style_epochs.h5')
OUT_DIR = os.path.join(DRIVE_BASE, 'vfr_channels')
LOCAL_DIR = '/content/_work_vfr_ch'

MODEL = ('WNVG', 'max')      # (graph type, pooling): the model chosen in Step A
CHANNELS = None              # None = all 60 channels; or a list such as ['TP8', 'PO8']
GROUP = 10                   # channels held in memory at once (10 channels ~ 0.5 GB)
N_NODES = 64
KERNEL_TAU = 3.0
# ====================================================================


# ------------------------------------------------------------ graph construction (same as make_vfr_9models.py)
def pool_epoch(x, how):
    seg = x.reshape(N_NODES, -1)
    return seg.max(1) if how == 'max' else seg.min(1) if how == 'min' else seg.mean(1)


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


def hvg_adjacency(x):
    n = len(x)
    A = np.zeros((n, n), dtype=bool)
    for a in range(n - 1):
        seg = x[a + 1:]
        prev = np.concatenate(([-np.inf], np.maximum.accumulate(seg)[:-1]))
        A[a, a + 1:] = prev < np.minimum(x[a], seg)
    return A | A.T


def graph_weights(vg, z):
    if vg == 'NVG':
        return nvg_adjacency(z).astype(np.float64)
    if vg == 'HVG':
        return hvg_adjacency(z).astype(np.float64)
    zz = (z - z.mean()) / (z.std() + 1e-12)
    t = np.arange(len(z), dtype=np.float64)
    d = np.sqrt((zz[:, None] - zz[None, :]) ** 2 + (t[:, None] - t[None, :]) ** 2)
    return np.where(nvg_adjacency(zz), np.exp(-d), 0.0)


def vfr_from_graph(z, W, tau=KERNEL_TAU):
    N = len(z)
    L = np.diag(W.sum(axis=1)) - W
    lam, U = np.linalg.eigh(L)
    g_hat = np.exp(-tau * lam / (lam[-1] + 1e-12))
    G = np.sqrt(N) * (U * g_hat) @ U.T
    S = (G * z[None, :]) @ U
    return (S ** 2).T


def make_picture(x_1280):
    vg, pool = MODEL
    z = pool_epoch(x_1280, pool)
    return np.log1p(np.maximum(vfr_from_graph(z, graph_weights(vg, z)), 0.0))


# ------------------------------------------------------------ io
def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def out_path(ch):
    return os.path.join(OUT_DIR, f"vfr_{ch}.h5")


def is_valid(path, n):
    try:
        with h5py.File(path, 'r') as f:
            return f['VFR'].shape == (n, N_NODES, N_NODES) and bool(f.attrs.get('complete', False))
    except Exception:
        return False


def load_group(f, idx):
    n = f['X'].shape[0]
    X = np.empty((n, len(idx), f['X'].shape[2]), dtype=np.float32)
    for s in range(0, n, 500):
        X[s:s + 500] = f['X'][s:s + 500][:, idx, :]
    return X


def save_channel(ch, pics, peak):
    n = len(pics)
    os.makedirs(LOCAL_DIR, exist_ok=True)
    local = os.path.join(LOCAL_DIR, f"vfr_{ch}.h5")
    with h5py.File(local, 'w') as f:
        f.create_dataset('VFR', data=pics.astype(np.float16), chunks=(min(64, n), N_NODES, N_NODES),
                         compression='gzip', compression_opts=1)
        f.create_dataset('peak_uv', data=peak)
        f.attrs['channel'] = ch
        f.attrs['model'] = f"{MODEL[0]}-{MODEL[1]}"
        f.attrs['transform'] = 'log1p'
        f.attrs['complete'] = True
    final = out_path(ch)
    for attempt in range(1, 4):
        try:
            shutil.copyfile(local, final + '.part')
            if not is_valid(final + '.part', n):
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
        names = [_s(c) for c in f['channels'][:]]
        n = f['X'].shape[0]
        chans = names if CHANNELS is None else CHANNELS
        missing = [c for c in chans if c not in names]
        if missing:
            raise RuntimeError(f"channels not in the EEG file: {missing}")
        meta_path = os.path.join(OUT_DIR, 'meta.npz')
        if not os.path.exists(meta_path):
            tmp = meta_path + '.part.npz'
            np.savez(tmp, y=f['y'][:].astype(int),
                     subject=np.array([str(_s(v)) for v in f['subject'][:]]),
                     dataset=np.array([str(_s(v)) for v in f['dataset'][:]]),
                     session=np.array([str(_s(v)) for v in f['session'][:]]),
                     epoch_idx=f['epoch_idx'][:].astype(int))
            os.replace(tmp, meta_path)
        todo = [c for c in chans if not is_valid(out_path(c), n)]
        print(f"Model {MODEL[0]}-{MODEL[1]}: {len(chans)} channels requested, {len(todo)} still to make "
              f"({n} clips each).")
        t_all = time.time()
        for g in range(0, len(todo), GROUP):
            grp = todo[g:g + GROUP]
            X = load_group(f, [names.index(c) for c in grp])
            for k, ch in enumerate(grp):
                t0 = time.time()
                pics = np.empty((n, N_NODES, N_NODES), dtype=np.float32)
                for i in range(n):
                    pics[i] = make_picture(X[i, k])
                save_channel(ch, pics, np.abs(X[:, k]).max(axis=1).astype(np.float32))
                done = g + k + 1
                print(f"  [{done}/{len(todo)}] {ch}: saved ({time.time() - t0:.0f}s, total {(time.time() - t_all) / 60:.1f} min)")
    print("\nDone. Files in", OUT_DIR)


if __name__ == '__main__':
    main()
