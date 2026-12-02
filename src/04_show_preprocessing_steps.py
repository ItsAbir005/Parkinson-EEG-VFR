# pip install -q mne openneuro-py

"""
SEE EVERY PREPROCESSING STEP ON ONE REAL RECORDING.
Downloads ONE real recording (first person of dataset A, then of dataset B), runs exactly the same steps
as the processing script, and draws the real signal after each step:

   1. raw, as downloaded
   2. average re-reference
   3. band-pass filter 0.5-45 Hz   (+ the power spectrum before / after)
   4. down-sample to 128 Hz        (zoomed in: you can see the actual readings)
   5. ICA eye-blink removal        (frontal channel Fp1, before / after, and the removed component)
   6. cut into 10 s clips          (whole recording with the clip boundaries)

Figures are shown here and saved in Drive/EEG_Pipeline_Project/data_inspection/ .
Nothing in your dataset files is changed.
"""

import os
import glob
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch
import mne
import openneuro as on

mne.set_log_level('ERROR')

DRIVE_BASE = '/content/drive/MyDrive/EEG_Pipeline_Project'
CHANNELS_JSON = os.path.join(DRIVE_BASE, 'paper_common_channels.json')
OUT_DIR = os.path.join(DRIVE_BASE, 'data_inspection')
DATASETS = {'A': 'ds008768', 'B': 'ds004584'}
RUN = ['A', 'B']
SUBJECT = {'A': None, 'B': None}        # None = first person in participants.tsv; or e.g. 'sub-10'
SHOW_CH = 'TP8'                         # channel drawn in steps 1, 2, 3, 4, 6
BLINK_CH = 'Fp1'                        # frontal channel drawn in step 5
WINDOW_SEC = 10
TARGET_SFREQ = 128.0
N_ICA = 20
EPOCH_SEC = 10
GREY, BLUE, ORANGE, TEAL = '#888780', '#2a78d6', '#eb6834', '#1baf7a'


def find_recording(ds_key, base):
    pat = '*.vhdr' if ds_key == 'A' else '*.set'
    files = sorted(glob.glob(os.path.join(base, '**', pat), recursive=True))
    if not files:
        raise RuntimeError("no recording file found")
    return files[0]


def read_raw(ds_key, path):
    if ds_key == 'A':
        return mne.io.read_raw_brainvision(path, preload=True, verbose=False)
    return mne.io.read_raw_eeglab(path, preload=True, verbose=False)


def uv(raw, ch):
    return raw.get_data(picks=[ch])[0] * 1e6


def run_steps(raw0, common, title, out_png):
    fs0 = raw0.info['sfreq']
    dur = raw0.n_times / fs0
    t0 = 30.0 if dur > 60 else 0.0
    t1 = t0 + WINDOW_SEC

    raw_sel = raw0.copy().pick(common)
    raw_sel.reorder_channels(common)
    raw_ref = raw_sel.copy().set_eeg_reference('average', projection=False)
    raw_bp = raw_ref.copy().filter(0.5, 45.0, fir_design='firwin')
    raw_rs = raw_bp.copy().resample(TARGET_SFREQ)

    # ICA exactly as in the processing script
    n_removed, src, comp_idx = 0, None, None
    raw_clean = raw_rs.copy()
    try:
        raw_ica = raw_rs.copy().filter(1.0, None, fir_design='firwin')
        ica = mne.preprocessing.ICA(n_components=N_ICA, method='fastica', max_iter=500, random_state=97)
        ica.fit(raw_ica)
        eog = [c for c in ['Fp1', 'Fp2'] if c in raw_rs.ch_names]
        inds, _ = ica.find_bads_eog(raw_ica, ch_name=eog, verbose=False)
        ica.exclude = list(inds)[:2]
        n_removed = len(ica.exclude)
        if n_removed:
            comp_idx = ica.exclude[0]
            src = ica.get_sources(raw_ica).get_data(picks=[comp_idx])[0]
        ica.apply(raw_clean)
    except Exception as e:
        print(f"   (ICA step failed: {e})")

    tt0, tt2 = raw_sel.times, raw_rs.times
    a_raw, a_ref, a_bp = uv(raw_sel, SHOW_CH), uv(raw_ref, SHOW_CH), uv(raw_bp, SHOW_CH)
    a_rs, a_clean = uv(raw_rs, SHOW_CH), uv(raw_clean, SHOW_CH)
    f_before, f_after = uv(raw_rs, BLINK_CH), uv(raw_clean, BLINK_CH)

    def win(t, a, lo, hi):
        m = (t >= lo) & (t < hi)
        return t[m], a[m]

    fig = plt.figure(figsize=(13, 19))
    gs = fig.add_gridspec(6, 2, width_ratios=[3, 1.15], hspace=0.62, wspace=0.18)

    def left(i, title_):
        ax = fig.add_subplot(gs[i, 0])
        ax.set_title(title_, fontsize=11, loc='left')
        ax.set_ylabel('uV')
        return ax

    ax = left(0, f"1. Raw, as downloaded  ({SHOW_CH}, {fs0:.0f} readings per second)")
    ax.plot(*win(tt0, a_raw, t0, t1), color=GREY, lw=0.8)
    ax.set_xlabel('seconds')
    ax = fig.add_subplot(gs[0, 1]); ax.axis('off')
    ax.text(0, 0.5, f"{raw_sel.info['nchan']} channels used\nrecording length {dur:.0f} s\n"
                    "Look for: slow drift\nand a large offset", fontsize=10, va='center')

    ax = left(1, "2. Average re-reference  (each channel minus the average of all channels)")
    ax.plot(*win(tt0, a_ref, t0, t1), color=BLUE, lw=0.8)
    ax.set_xlabel('seconds')
    ax = fig.add_subplot(gs[1, 1]); ax.axis('off')
    ax.text(0, 0.5, "Common shared signal\nremoved from every\nchannel", fontsize=10, va='center')

    ax = left(2, "3. Band-pass filter 0.5-45 Hz  (slow drift and fast noise cut away)")
    ax.plot(*win(tt0, a_ref, t0, t1), color=GREY, lw=0.7, alpha=0.7, label='before filter')
    ax.plot(*win(tt0, a_bp, t0, t1), color=BLUE, lw=0.9, label='after filter')
    ax.legend(loc='upper right', fontsize=9); ax.set_xlabel('seconds')
    ax = fig.add_subplot(gs[2, 1])
    nper = int(min(len(a_ref), fs0 * 4))
    f1, p1 = welch(a_ref, fs=fs0, nperseg=nper)
    f2, p2 = welch(a_bp, fs=fs0, nperseg=nper)
    ax.semilogy(f1, p1, color=GREY, label='before'); ax.semilogy(f2, p2, color=BLUE, label='after')
    ax.axvline(0.5, color='k', lw=0.5, ls='--'); ax.axvline(45, color='k', lw=0.5, ls='--')
    ax.set_xlim(0, min(80, fs0 / 2)); ax.set_xlabel('Hz'); ax.set_title('energy per frequency', fontsize=10)
    ax.legend(fontsize=8)

    ax = left(3, f"4. Down-sample to {TARGET_SFREQ:.0f} Hz  (zoomed in on 0.5 seconds: every dot is one reading)")
    z0 = t0 + 2.0
    x_o, y_o = win(tt0, a_bp, z0, z0 + 0.5)
    x_r, y_r = win(tt2, a_rs, z0, z0 + 0.5)
    ax.plot(x_o, y_o, color=GREY, lw=0.6)
    ax.plot(x_o, y_o, 'o', color=GREY, ms=2.5, label=f'before: {fs0:.0f}/s ({len(x_o)} dots)')
    ax.plot(x_r, y_r, 'o', color=ORANGE, ms=6, mfc='none', mew=1.4,
            label=f'after: {TARGET_SFREQ:.0f}/s ({len(x_r)} dots)')
    ax.legend(loc='upper right', fontsize=9); ax.set_xlabel('seconds')
    ax = fig.add_subplot(gs[3, 1]); ax.axis('off')
    ax.text(0, 0.5, f"About {fs0 / TARGET_SFREQ:.1f}x fewer\nreadings, same wave\n(after filtering at 45 Hz\nnothing is lost)",
            fontsize=10, va='center')

    ax = left(4, f"5. ICA eye-blink removal  ({BLINK_CH}, frontal, near the eyes)")
    d = np.abs(f_before - f_after)
    k = int(np.argmax(np.convolve(d, np.ones(int(TARGET_SFREQ * WINDOW_SEC)), mode='valid'))) if n_removed else int(t0 * TARGET_SFREQ)
    b0 = k / TARGET_SFREQ
    ax.plot(*win(tt2, f_before, b0, b0 + WINDOW_SEC), color=GREY, lw=0.8, label='before ICA')
    ax.plot(*win(tt2, f_after, b0, b0 + WINDOW_SEC), color=TEAL, lw=0.9, label='after ICA')
    ax.legend(loc='upper right', fontsize=9); ax.set_xlabel('seconds')
    ax = fig.add_subplot(gs[4, 1])
    if src is not None:
        ax.plot(*win(tt2, src, b0, b0 + WINDOW_SEC), color=ORANGE, lw=0.8)
        ax.set_title(f'removed component ({n_removed} removed)', fontsize=10)
        ax.set_xlabel('seconds'); ax.set_yticks([])
    else:
        ax.axis('off'); ax.text(0, 0.5, "No blink component\nwas found in this\nrecording (nothing\nremoved)", fontsize=10, va='center')

    ax = left(5, f"6. Cut into {EPOCH_SEC} s clips  (whole recording, one channel, after all steps)")
    ax.plot(tt2, a_clean, color=BLUE, lw=0.4)
    n_clips = int(len(tt2) // (TARGET_SFREQ * EPOCH_SEC))
    for i in range(n_clips):
        if i % 2 == 0:
            ax.axvspan(i * EPOCH_SEC, (i + 1) * EPOCH_SEC, color=TEAL, alpha=0.12, lw=0)
    ax.axvspan(n_clips * EPOCH_SEC, tt2[-1], color=GREY, alpha=0.25, lw=0)
    ax.set_xlabel('seconds'); ax.set_xlim(0, tt2[-1])
    ax = fig.add_subplot(gs[5, 1]); ax.axis('off')
    ax.text(0, 0.5, f"{n_clips} clips of {EPOCH_SEC} s\n= {n_clips} x {int(TARGET_SFREQ * EPOCH_SEC)} numbers\nper channel\n(grey end piece is dropped)",
            fontsize=10, va='center')

    fig.suptitle(title, fontsize=13, y=0.915)
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(out_png, dpi=120, bbox_inches='tight')
    plt.show()
    return n_clips


def main():
    if not os.path.ismount('/content/drive'):
        try:
            from google.colab import drive
            drive.mount('/content/drive')
        except Exception as e:
            print(f"Could not mount Drive automatically: {e}")
        if not os.path.ismount('/content/drive'):
            raise RuntimeError("Google Drive is not mounted. Mount it and run again.")
    with open(CHANNELS_JSON) as f:
        common = json.load(f)
    for ds_key in RUN:
        tmp = f'/content/show_{ds_key}'
        shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
        on.download(dataset=DATASETS[ds_key], target_dir=tmp, include=['participants.tsv'])
        sub = SUBJECT[ds_key] or pd.read_csv(os.path.join(tmp, 'participants.tsv'), sep='\t')['participant_id'].iloc[0]
        print(f"\n=== dataset {ds_key}: downloading {sub} ===")
        on.download(dataset=DATASETS[ds_key], target_dir=tmp, include=[f"{sub}/"])
        path = find_recording(ds_key, tmp)
        print("recording:", os.path.relpath(path, tmp))
        raw = read_raw(ds_key, path)
        run_steps(raw, common, f"Dataset {ds_key} - {sub} - {os.path.basename(path)}",
                  os.path.join(OUT_DIR, f'preprocessing_steps_{ds_key}.png'))
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nSaved in {OUT_DIR}")


if __name__ == '__main__':
    main()
