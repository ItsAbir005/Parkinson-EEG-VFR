# pip install -q mne openneuro-py h5py

"""
STAGE 1 - Build a paper-style EEG epoch dataset (HDF5) from the raw OpenNeuro files.

Follows Anuraj & Menon (IEEE Sensors J. 2025), Sec. III-A / IV-A / IV-B:
  common channels -> average re-reference -> band-pass 0.5-45 Hz -> down-sample to 128 Hz
  -> ICA (remove eye-movement components) -> non-overlapping 10 s epochs (128 x 10 = 1280 samples)
  Only recordings of >= 2 min are used.

SAFE SAVING (why this version exists): appending to one big HDF5 file directly on Google Drive can
get corrupted when Colab disconnects mid-write. So instead:
  1. every recording is saved as its OWN small file  Drive/.../paper_recordings/<id>.npz
     (written to local disk first, copied to Drive as .part, then renamed = all-or-nothing)
  2. at the end, all recordings are merged into ONE HDF5 (built on local disk, then copied to Drive)
Resuming = "which files already exist in paper_recordings/". Nothing else can get out of sync.

Final output (OUT_H5):
  X (N_epochs, C, 1280) float32 microvolts | y (1=PD, 0=control) | subject (USE AS CV GROUP)
  session | dataset | rec_key | epoch_idx | channels
"""

import os
import re
import csv
import glob
import json
import shutil
import time
import gc
import traceback

import numpy as np
import pandas as pd
import h5py
import mne
import openneuro as on

mne.set_log_level('ERROR')

# ============================== CONFIG ==============================
DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
REC_DIR = os.path.join(DRIVE_BASE, 'paper_recordings')          # one .npz per recording
OUT_H5 = os.path.join(DRIVE_BASE, 'paper_style_epochs.h5')      # merged result
OUT_META_CSV = os.path.join(DRIVE_BASE, 'paper_style_epoch_metadata.csv')
LOG_CSV = os.path.join(DRIVE_BASE, 'paper_log.csv')             # info only, not used for resuming
CHANNELS_JSON = os.path.join(DRIVE_BASE, 'paper_common_channels.json')
LOCAL_DIR = '/content/_work'                                    # fast local scratch disk

TARGET_SFREQ = 128.0
L_FREQ, H_FREQ = 0.5, 45.0
EPOCH_SEC = 10
EPOCH_LEN = int(TARGET_SFREQ * EPOCH_SEC)      # 1280
MIN_DURATION_SEC = 120                          # paper: recordings with >= 2 min
MAX_EPOCHS_PER_RECORDING = None                 # e.g. 20 to cap/balance; None = keep all

N_ICA_COMPONENTS = 20
EOG_PROXY_CHANNELS = ['Fp1', 'Fp2']             # these datasets have no EOG channel
MAX_ICA_EXCLUDE = 2

# The paper used ON-medication recordings only. Dataset A has ses-01..ses-04 per participant.
# Put the sessions to keep here, e.g. {'A': ['ses-01'], 'B': None}. None = keep everything.
KEEP_SESSIONS = {'A': None, 'B': None}

MAX_CONSECUTIVE_FAILURES = 5    # stop instead of burning hours on a systematic problem
MERGE_AT_END = True             # build the single HDF5 when all downloads are done
MERGE_ONLY = False              # True = skip downloading, just (re)build the HDF5 from saved files

DATASETS = {
    'A': {'id': 'ds008768', 'temp_dir': '/content/run_temp_A'},
    'B': {'id': 'ds004584', 'temp_dir': '/content/run_temp_B'},
}
# ====================================================================


class TooManyFailures(RuntimeError):
    pass


# ---------------------------- helpers ----------------------------
def load_participants(ds_info):
    on.download(dataset=ds_info['id'], target_dir=ds_info['temp_dir'], include=['participants.tsv'])
    return pd.read_csv(os.path.join(ds_info['temp_dir'], 'participants.tsv'), sep='\t')


def find_group_col(df):
    for c in ['group', 'GROUP', 'Group', 'diagnosis', 'Diagnosis']:
        if c in df.columns:
            return c
    raise ValueError(f"No group column found in participants.tsv. Columns: {list(df.columns)}")


def get_diagnosis(value):
    g = str(value).lower()
    return 1 if ('pd' in g or 'parkinson' in g) else 0


def find_recording_files(ds_key, base_dir, sub_id):
    pattern = '*.vhdr' if ds_key == 'A' else '*.set'
    return sorted(glob.glob(os.path.join(base_dir, sub_id, '**', pattern), recursive=True))


def session_from_path(path):
    return next((p for p in path.split(os.sep) if p.startswith('ses-')), 'none')


def read_raw(ds_key, path, preload=False):
    if ds_key == 'A':
        return mne.io.read_raw_brainvision(path, preload=preload, verbose=False)
    return mne.io.read_raw_eeglab(path, preload=preload, verbose=False)


def eeg_names(raw):
    return [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]


def discover_common_channels():
    """Intersection of EEG channel names of both datasets."""
    if os.path.exists(CHANNELS_JSON):
        with open(CHANNELS_JSON) as f:
            return json.load(f)
    names = {}
    for key, info in DATASETS.items():
        shutil.rmtree(info['temp_dir'], ignore_errors=True)
        os.makedirs(info['temp_dir'], exist_ok=True)
        sub = load_participants(info)['participant_id'].iloc[0]
        on.download(dataset=info['id'], target_dir=info['temp_dir'], include=[f"{sub}/"])
        files = find_recording_files(key, info['temp_dir'], sub)
        if not files:
            raise RuntimeError(f"No recording files found for {sub} in dataset {key}")
        names[key] = eeg_names(read_raw(key, files[0]))
        shutil.rmtree(info['temp_dir'], ignore_errors=True)
    set_b = set(names['B'])
    common = [c for c in names['A'] if c in set_b]
    print(f"Common EEG channels: {len(common)} (A has {len(names['A'])}, B has {len(names['B'])})")
    for ch in ['TP8', 'PO8', 'P6', 'TP9', 'P8']:
        if ch not in common:
            print(f"WARNING: paper's top channel {ch} is not in the common channel list")
    with open(CHANNELS_JSON, 'w') as f:
        json.dump(common, f)
    return common


# ------------------------- preprocessing -------------------------
def preprocess_to_epochs(raw, common):
    """raw: mne Raw (any sfreq). Returns (epochs[N,C,1280] float32 in uV, info dict)."""
    raw.load_data()
    raw.pick(common)
    raw.reorder_channels(common)
    raw.set_eeg_reference('average', projection=False)
    raw.filter(L_FREQ, H_FREQ, fir_design='firwin')
    raw.resample(TARGET_SFREQ)

    n_removed, ica_ok = 0, False
    try:
        raw_ica = raw.copy().filter(1.0, None, fir_design='firwin')   # ICA fits better with >=1 Hz
        ica = mne.preprocessing.ICA(n_components=N_ICA_COMPONENTS, method='fastica',
                                    max_iter=500, random_state=97)
        ica.fit(raw_ica)
        eog_chs = [c for c in EOG_PROXY_CHANNELS if c in raw.ch_names]
        if eog_chs:
            inds, _ = ica.find_bads_eog(raw_ica, ch_name=eog_chs, verbose=False)
            ica.exclude = list(inds)[:MAX_ICA_EXCLUDE]
            ica.apply(raw)
            n_removed = len(ica.exclude)
        ica_ok = True
    except Exception as e:
        print(f"   ICA failed ({e}); continuing without ICA")

    data = raw.get_data() * 1e6                       # volts -> microvolts
    n_ep = data.shape[1] // EPOCH_LEN
    if MAX_EPOCHS_PER_RECORDING:
        n_ep = min(n_ep, MAX_EPOCHS_PER_RECORDING)
    data = data[:, :n_ep * EPOCH_LEN].reshape(data.shape[0], n_ep, EPOCH_LEN).transpose(1, 0, 2)
    return data.astype(np.float32), {'n_ica_removed': n_removed, 'ica_ok': ica_ok}


# ------------------- per-recording files (resume) -------------------
def make_rec_id(ds_key, sub_id, ses, fname):
    stem = os.path.splitext(fname)[0]
    return re.sub(r'[^A-Za-z0-9_.-]', '_', f"{ds_key}__{sub_id}__{ses}__{stem}")


def _saved_files(ds_key=None):
    pre = f"{ds_key}__" if ds_key else ""
    return [p for ext in ('.npz', '.skip') for p in glob.glob(os.path.join(REC_DIR, f"{pre}*{ext}"))]


def done_ids():
    return {os.path.splitext(os.path.basename(p))[0] for p in _saved_files()}


def done_subjects(ds_key):
    """Participants with saved files, except the most recently saved one
    (the last run may have stopped midway through their recordings)."""
    files = _saved_files(ds_key)
    if not files:
        return set()
    newest = max(files, key=os.path.getmtime)
    newest_sub = os.path.basename(newest).split('__')[1]
    return {os.path.basename(p).split('__')[1] for p in files} - {newest_sub}


def save_recording(epochs, label, ds_key, sub_id, ses, rid, channels):
    """Atomic save: local temp file -> Drive '.part' -> rename. A half-written file never has
    its final name, so an interruption can't leave a corrupt recording behind."""
    os.makedirs(LOCAL_DIR, exist_ok=True)
    os.makedirs(REC_DIR, exist_ok=True)
    n = epochs.shape[0]
    subject = f"{ds_key}_{sub_id}"
    tmp_local = os.path.join(LOCAL_DIR, f"{rid}.npz")
    np.savez_compressed(tmp_local, X=epochs, y=np.full(n, label, dtype=np.int8),
                        subject=np.array([subject] * n), session=np.array([ses] * n),
                        dataset=np.array([ds_key] * n), rec_key=np.array([rid] * n),
                        epoch_idx=np.arange(n, dtype=np.int16), channels=np.array(channels))
    final = os.path.join(REC_DIR, rid + '.npz')
    last_err = None
    for attempt in range(1, 4):                      # Drive can hiccup: copy, verify, retry
        try:
            shutil.copyfile(tmp_local, final + '.part')
            with np.load(final + '.part') as z:      # read it back from Drive to prove it's intact
                ok = z['X'].shape == epochs.shape and np.array_equal(z['X'][:1], epochs[:1])
            if not ok:
                raise IOError("verification mismatch after copy")
            os.replace(final + '.part', final)
            os.remove(tmp_local)
            return
        except Exception as e:
            last_err = e
            print(f"   save attempt {attempt} failed ({e}); retrying ...")
            time.sleep(5)
    raise IOError(f"could not save {rid} to Drive after 3 attempts: {last_err}")


def mark_skipped(rid, reason):
    os.makedirs(REC_DIR, exist_ok=True)
    with open(os.path.join(REC_DIR, rid + '.skip'), 'w') as f:
        f.write(reason)


# ------------------------------ merge ------------------------------
STR = h5py.string_dtype()
STR_FIELDS = ['subject', 'session', 'dataset', 'rec_key']


def append_epochs(out_h5, epochs, label, subject, ses, ds_key, rec_key, channels):
    n, n_ch, n_t = epochs.shape
    with h5py.File(out_h5, 'a') as f:
        if 'X' not in f:
            f.create_dataset('X', shape=(0, n_ch, n_t), maxshape=(None, n_ch, n_t),
                             chunks=(1, n_ch, n_t), dtype='float32',
                             compression='gzip', compression_opts=4)
            f.create_dataset('y', shape=(0,), maxshape=(None,), dtype='int8')
            f.create_dataset('epoch_idx', shape=(0,), maxshape=(None,), dtype='int16')
            for name in STR_FIELDS:
                f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=STR)
            f.create_dataset('channels', data=np.array(channels, dtype=object), dtype=STR)
            f.attrs['sfreq'] = TARGET_SFREQ
            f.attrs['units'] = 'microvolts'
            f.attrs['epoch_seconds'] = EPOCH_SEC
        old = f['X'].shape[0]
        new = old + n
        for name in ['X', 'y', 'epoch_idx'] + STR_FIELDS:
            f[name].resize(new, axis=0)
        f['X'][old:new] = epochs
        f['y'][old:new] = np.full(n, label, dtype='int8')
        f['epoch_idx'][old:new] = np.arange(n, dtype='int16')
        f['subject'][old:new] = [subject] * n
        f['session'][old:new] = [ses] * n
        f['dataset'][old:new] = [ds_key] * n
        f['rec_key'][old:new] = [rec_key] * n


def export_metadata_csv(h5_path):
    with h5py.File(h5_path, 'r') as f:
        def col(name):
            return [(x.decode() if isinstance(x, bytes) else x) for x in f[name][:]]
        meta = pd.DataFrame({'row': np.arange(f['X'].shape[0]), 'subject': col('subject'),
                             'session': col('session'), 'dataset': col('dataset'),
                             'rec_key': col('rec_key'), 'epoch_idx': f['epoch_idx'][:],
                             'y': f['y'][:]})
    meta.to_csv(OUT_META_CSV, index=False)
    print(f"Wrote {OUT_META_CSV}: {len(meta)} epochs, {meta['subject'].nunique()} subjects")
    print(meta.groupby('dataset').agg(epochs=('y', 'size'), subjects=('subject', 'nunique'),
                                      pd_epochs=('y', 'sum')))


def merge_to_h5():
    """Combine all saved recordings into one HDF5 (built on local disk, copied to Drive)."""
    files = sorted(glob.glob(os.path.join(REC_DIR, '*.npz')))
    if not files:
        print("No saved recordings to merge yet.")
        return
    os.makedirs(LOCAL_DIR, exist_ok=True)
    local_h5 = os.path.join(LOCAL_DIR, 'paper_style_epochs_local.h5')
    if os.path.exists(local_h5):
        os.remove(local_h5)
    n_ok = 0
    for p in files:
        try:
            with np.load(p) as z:
                X = z['X']
                y = int(z['y'][0])
                subject = str(z['subject'][0])
                ses = str(z['session'][0])
                ds_key = str(z['dataset'][0])
                rid = str(z['rec_key'][0])
                channels = [str(c) for c in z['channels']]
        except Exception as e:
            print(f"   unreadable, ignored: {os.path.basename(p)} ({e})")
            continue
        append_epochs(local_h5, X, y, subject, ses, ds_key, rid, channels)
        n_ok += 1
    shutil.copyfile(local_h5, OUT_H5 + '.part')
    os.replace(OUT_H5 + '.part', OUT_H5)
    print(f"Merged {n_ok}/{len(files)} recordings into {OUT_H5}")
    export_metadata_csv(local_h5)
    os.remove(local_h5)


# ------------------------------- misc -------------------------------
LOG_COLS = ['dataset', 'participant_id', 'session_id', 'file', 'status',
            'error_message', 'duration_sec', 'n_epochs', 'n_ica_removed']


def log(ds_key, sub, ses, fname, status, err='', dur=0.0, n_ep=0, n_ica=0):
    new = not os.path.exists(LOG_CSV) or os.path.getsize(LOG_CSV) == 0
    with open(LOG_CSV, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_COLS)
        w.writerow([ds_key, sub, ses, fname, status, err, round(dur, 1), n_ep, n_ica])


def ensure_drive():
    """After a Colab runtime reset Drive is unmounted, and os.makedirs would silently create a
    fake local folder -> progress is lost and everything restarts from scratch. Mount or stop."""
    if not os.path.isdir('/content/drive/MyDrive'):
        try:
            from google.colab import drive
            drive.mount('/content/drive')
        except Exception as e:
            print(f"Could not mount Drive automatically: {e}")
    if not os.path.isdir('/content/drive/MyDrive'):
        raise RuntimeError("Google Drive is not mounted. Mount it first "
                           "(from google.colab import drive; drive.mount('/content/drive')) "
                           "and run this cell again.")


def check_old_h5():
    """Move an unreadable (corrupted) merged file out of the way."""
    if os.path.exists(OUT_H5):
        try:
            h5py.File(OUT_H5, 'r').close()
        except OSError as e:
            bad = OUT_H5 + '.corrupt'
            os.replace(OUT_H5, bad)
            print(f"WARNING: {OUT_H5} was corrupted ({e}).\n   Moved to {bad} - you can delete it. "
                  f"It will be rebuilt from the per-recording files.")


# -------------------------------- main --------------------------------
def main():
    ensure_drive()
    os.makedirs(DRIVE_BASE, exist_ok=True)
    os.makedirs(REC_DIR, exist_ok=True)
    os.makedirs(LOCAL_DIR, exist_ok=True)
    check_old_h5()

    ids = done_ids()
    n_npz = len(glob.glob(os.path.join(REC_DIR, '*.npz')))
    print(f"Already saved: {n_npz} recordings ({len(ids) - n_npz} skipped-as-too-short).")

    if MERGE_ONLY:
        merge_to_h5()
        return

    common = discover_common_channels()
    print(f"Using {len(common)} channels.")
    consecutive_failures = 0

    for ds_key, ds_info in DATASETS.items():
        print(f"\n=== Dataset {ds_key} ({ds_info['id']}) ===")
        shutil.rmtree(ds_info['temp_dir'], ignore_errors=True)
        os.makedirs(ds_info['temp_dir'], exist_ok=True)
        skip_subjects = done_subjects(ds_key)
        print(f"Skipping {len(skip_subjects)} already-completed participants.")

        try:
            parts_df = load_participants(ds_info)
            group_col = find_group_col(parts_df)
            print(f"Group column '{group_col}' values:\n{parts_df[group_col].value_counts(dropna=False)}")
            print("^ Check that PD/control labels look right (PD -> 1, everything else -> 0).")

            for _, row in parts_df.iterrows():
                sub_id = row['participant_id']
                if sub_id in skip_subjects:
                    continue
                label = get_diagnosis(row[group_col])
                cur_file, cur_ses = '', 'none'
                try:
                    print(f"Downloading {sub_id} ({ds_key}) ...")
                    on.download(dataset=ds_info['id'], target_dir=ds_info['temp_dir'],
                                include=[f"{sub_id}/"])
                    files = find_recording_files(ds_key, ds_info['temp_dir'], sub_id)
                    if not files:
                        print(f"No recording files for {sub_id}")
                    for fpath in files:
                        cur_file = os.path.basename(fpath)
                        cur_ses = session_from_path(fpath)
                        keep = KEEP_SESSIONS.get(ds_key)
                        if keep is not None and cur_ses not in keep:
                            continue
                        rid = make_rec_id(ds_key, sub_id, cur_ses, cur_file)
                        if rid in ids:
                            continue
                        raw = read_raw(ds_key, fpath)
                        dur = raw.n_times / raw.info['sfreq']
                        if dur < MIN_DURATION_SEC:
                            mark_skipped(rid, f'too short ({dur:.0f}s)')
                            ids.add(rid)
                            log(ds_key, sub_id, cur_ses, cur_file, 'skipped', f'too short ({dur:.0f}s)', dur)
                            print(f"   skipped {cur_file}: only {dur:.0f}s")
                            continue
                        print(f"   processing {cur_file} ({dur:.0f}s) - filtering + ICA can take a minute or more ...")
                        t0 = time.time()
                        epochs, info = preprocess_to_epochs(raw, common)
                        save_recording(epochs, label, ds_key, sub_id, cur_ses, rid, common)
                        ids.add(rid)
                        log(ds_key, sub_id, cur_ses, cur_file, 'success', '', dur,
                            epochs.shape[0], info['n_ica_removed'])
                        print(f"   OK {cur_file}: {epochs.shape[0]} epochs, "
                              f"ICA removed {info['n_ica_removed']}, {time.time() - t0:.0f}s")
                        consecutive_failures = 0
                        del raw, epochs
                        gc.collect()
                except Exception as e:
                    print(f"Failed {sub_id} ({cur_file}): {type(e).__name__}: {e}")
                    traceback.print_exc(limit=3)
                    log(ds_key, sub_id, cur_ses, cur_file, 'failed', str(e))
                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        raise TooManyFailures(
                            f"{consecutive_failures} failures in a row - stopping so hours aren't wasted. "
                            f"Last error: {e}")
                finally:
                    shutil.rmtree(os.path.join(ds_info['temp_dir'], sub_id), ignore_errors=True)
        except TooManyFailures:
            raise
        except Exception as e:
            print(f"Fatal error in dataset {ds_key}: {e}")

    if MERGE_AT_END:
        merge_to_h5()


if __name__ == '__main__':
    main()
