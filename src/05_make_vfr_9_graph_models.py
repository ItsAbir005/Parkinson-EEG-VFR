"""
MAKE THE VFR PICTURES FOR ALL 9 GRAPH-SIGNAL MODELS  (the paper's Table I)

Input : paper_style_epochs.h5   (your processed EEG, only READ, never changed)
Output: one file per model in Drive/EEG_Pipeline_Project/vfr_9models/
            vfr_WNVG-max.h5, vfr_WNVG-min.h5, ... vfr_HVG-avg.h5      (9 files)

The 9 models = 3 visibility-graph types x 3 pooling types
        NVG, WNVG, HVG         x   max, min, avg
For every 10 s clip and every chosen channel:
   pool the 1280 samples into 64 numbers  ->  build the graph  ->  graph Fourier transform  ->  64 x 64 picture

Each output file holds:
   VFR      (n_clips, n_channels, 64, 64)  float16   ALREADY log-transformed: value = log(1 + |S|^2)
   y        1 = PD, 0 = control            subject / session / dataset / epoch_idx (same order as the EEG file)
   peak_uv  biggest absolute amplitude of each clip on the chosen channels (to drop artifact clips later)
   channels names of the chosen channels
Rows are in the SAME ORDER as paper_style_epochs.h5, so row i here = clip i there.

Safe: each file is built on Colab's local disk, copied to Drive under a temporary name, checked, then
renamed. If Colab stops, run again: finished models are skipped.
"""

import os
import time
import shutil
import numpy as np
import h5py

# ============================== CONFIG ==============================
DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
EPOCH_H5 = os.path.join(DRIVE_BASE, 'paper_style_epochs.h5')
OUT_DIR = os.path.join(DRIVE_BASE, 'vfr_9models')
LOCAL_DIR = '/content/_work_vfr9'

# Channels to make pictures for. Add more names here to get more pictures per clip.
# (the paper's top channels, common to both of its datasets: TP8, PO8, P6)
CHANNELS = ['TP8', 'PO8', 'P6']

N_NODES = 64            # 64 pieces of 20 samples per clip
KERNEL_TAU = 3.0        # exponential window  exp(-tau * lambda / lambda_max)
MODELS = [(vg, pool) for vg in ['WNVG', 'NVG', 'HVG'] for pool in ['max', 'min', 'avg']]
# ====================================================================


def mname(m):
    return f"{m[0]}-{m[1]}"


# ------------------------------------------------------------ graph construction
def pool_epoch(x, how):
    seg = x.reshape(N_NODES, -1)
    return seg.max(1) if how == 'max' else seg.min(1) if how == 'min' else seg.mean(1)


def nvg_adjacency(x):
    """Natural visibility graph (Lacasa 2008): i and j linked if the straight line between their tops
    is not blocked by any bar in between."""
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
    """Horizontal visibility graph: i and j linked if every value between them is lower than both."""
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
    zz = (z - z.mean()) / (z.std() + 1e-12)               # WNVG: link strength = exp(-distance)
    t = np.arange(len(z), dtype=np.float64)
    d = np.sqrt((zz[:, None] - zz[None, :]) ** 2 + (t[:, None] - t[None, :]) ** 2)
    return np.where(nvg_adjacency(zz), np.exp(-d), 0.0)


def vfr_from_graph(z, W, tau=KERNEL_TAU):
    """Windowed graph Fourier transform of the graph signal z on graph W -> |S|^2, shape (freq, vertex)."""
    N = len(z)
    L = np.diag(W.sum(axis=1)) - W
    lam, U = np.linalg.eigh(L)
    g_hat = np.exp(-tau * lam / (lam[-1] + 1e-12))
    G = np.sqrt(N) * (U * g_hat) @ U.T
    S = (G * z[None, :]) @ U
    return (S ** 2).T


def make_picture(x_1280, model):
    vg, pool = model
    z = pool_epoch(x_1280, pool)
    return np.log1p(np.maximum(vfr_from_graph(z, graph_weights(vg, z)), 0.0))


# ------------------------------------------------------------ io
def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def load_selected(h5_path, channels):
    with h5py.File(h5_path, 'r') as f:
        names = [_s(c) for c in f['channels'][:]]
        missing = [c for c in channels if c not in names]
        if missing:
            raise RuntimeError(f"channels not in the EEG file: {missing}")
        ci = [names.index(c) for c in channels]
        n = f['X'].shape[0]
        X = np.empty((n, len(ci), f['X'].shape[2]), dtype=np.float32)
        for s in range(0, n, 500):
            X[s:s + 500] = f['X'][s:s + 500][:, ci, :]
        meta = {k: f[k][:] for k in ['y', 'subject', 'session', 'dataset', 'epoch_idx']}
    return X, meta


def out_path(model):
    return os.path.join(OUT_DIR, f"vfr_{mname(model)}.h5")


def is_valid(path, n, n_ch):
    try:
        with h5py.File(path, 'r') as f:
            return f['VFR'].shape == (n, n_ch, N_NODES, N_NODES) and bool(f.attrs.get('complete', False))
    except Exception:
        return False


def build_and_save(model, X, meta, peak):
    n, C = X.shape[:2]
    os.makedirs(LOCAL_DIR, exist_ok=True)
    local = os.path.join(LOCAL_DIR, f"vfr_{mname(model)}.h5")
    if os.path.exists(local):
        os.remove(local)
    t0 = time.time()
    with h5py.File(local, 'w') as f:
        dv = f.create_dataset('VFR', shape=(n, C, N_NODES, N_NODES), dtype='float16',
                              chunks=(1, C, N_NODES, N_NODES), compression='gzip', compression_opts=1)
        for s in range(0, n, 500):
            e = min(s + 500, n)
            blk = np.empty((e - s, C, N_NODES, N_NODES), dtype=np.float32)
            for i in range(s, e):
                for c in range(C):
                    blk[i - s, c] = make_picture(X[i, c], model)
            dv[s:e] = blk.astype(np.float16)
            if (e % 3000 < 500) or e == n:
                print(f"      {e}/{n} clips ({time.time() - t0:.0f}s)")
        for k, v in meta.items():
            f.create_dataset(k, data=v)
        f.create_dataset('peak_uv', data=peak)
        f.create_dataset('channels', data=np.array(CHANNELS, dtype=object), dtype=h5py.string_dtype())
        f.attrs['model'] = mname(model)
        f.attrs['transform'] = 'log1p'
        f.attrs['complete'] = True
    final = out_path(model)
    for attempt in range(1, 4):                              # copy to Drive, verify, then rename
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
    try:                                                     # tiny matrices: extra threads only slow things down
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Reading channels {CHANNELS} from the EEG file ...")
    X, meta = load_selected(EPOCH_H5, CHANNELS)
    peak = np.abs(X).max(axis=(1, 2)).astype(np.float32)
    n, C = X.shape[:2]
    print(f"{n} clips x {C} channels. Pictures per model: {n * C}. Models: {len(MODELS)}.")
    for mi, model in enumerate(MODELS, 1):
        name = mname(model)
        if is_valid(out_path(model), n, C):
            print(f"[{mi}/{len(MODELS)}] {name}: already done, skipping")
            continue
        print(f"[{mi}/{len(MODELS)}] {name}: making pictures ...")
        t0 = time.time()
        build_and_save(model, X, meta, peak)
        mb = os.path.getsize(out_path(model)) / 1e6
        print(f"   saved vfr_{name}.h5 ({mb:.0f} MB, {(time.time() - t0) / 60:.1f} min)")
    print("\nFiles in", OUT_DIR)
    for m in MODELS:
        p = out_path(m)
        print(f"  {os.path.basename(p):22s}", f"{os.path.getsize(p) / 1e6:7.0f} MB" if os.path.exists(p) else "  missing")


if __name__ == '__main__':
    main()
