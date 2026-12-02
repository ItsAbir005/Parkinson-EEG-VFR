# Parkinson's disease detection from resting EEG: visibility-graph VFR and a connectivity variant

A replication-and-extension study of the visibility-graph + vertex-frequency representation (VFR) approach of
Anuraj & Menon (IEEE Sensors Journal, 2025), run on two public OpenNeuro resting-EEG datasets
(`ds008768` = dataset A, `ds004584` = dataset B). The main outcome is a **data-leakage finding** and an honest,
leak-free estimate of performance, not a high score.

## Findings

1. **Cross-dataset AUC of 1.000 was an artefact.** Training on A and testing on B gave a person-level AUC of 1.000, yet every
   single channel scored only 0.50-0.63 inside A. `src/10_diagnose_shortcut.py` checks class balance, duplicates and group artefacts;
   `src/11_find_duplicates.py` then showed that **131 of the 149 recordings in dataset B were copies of recordings in dataset A**
   (matched on average band-power profiles *and* near-identical clips, correlation > 0.99).
2. **Leak-free evaluation.** After removing duplicates, evaluation uses dataset A only (**311 people**) with **person-wise
   5-fold cross-validation** (all clips of a person are on the same side of the split, identical folds for every model).
   Scores are per person (average of that person's clip probabilities).
3. **Result: person-level AUC 0.64 (bootstrap 95% CI 0.58-0.71)** for the best connectivity-VFR model (delta + alpha + WNVG-degree
   as the three image layers; ensemble 0.643, ResNet-50 alone 0.642). This is modest. It is what remains once the leak is gone,
   and it is close to the 0.5-0.63 range of single channels in dataset A. Full table below.
4. **Connectivity VFR (my extension).** The paper builds one VFR image per channel. Here all 60 channels form **one graph**
   (edge weight = |correlation| between channels in a 10 s clip; node value = log band power or the channel's WNVG-Max degree),
   giving **one 60 x 60 image per clip instead of 60**, about 60x fewer images to compute and train on.

### Results (dataset A only, 311 people, person-wise 5-fold CV, 1000 bootstrap resamples of people)

| Graph signals (image layers) | Model | AUC, mean of folds (std) | Pooled person AUC (95% CI) | Balanced acc. |
| :--- | :--- | :--- | :--- | :--- |
| delta + alpha + WNVG-degree | ResNet-50 | 0.642 (0.053) | 0.642 (0.579-0.706) | 0.557 |
| delta + alpha + WNVG-degree | ViT-B/16 | 0.628 (0.061) | 0.628 (0.560-0.692) | 0.581 |
| delta + alpha + WNVG-degree | **Ensemble** | 0.641 (0.066) | **0.643 (0.578-0.710)** | 0.571 |
| delta | ResNet-50 | 0.617 (0.077) | 0.618 (0.553-0.687) | 0.574 |
| delta | ViT-B/16 | 0.572 (0.053) | 0.576 (0.508-0.642) | 0.553 |
| delta | Ensemble | 0.612 (0.061) | 0.615 (0.545-0.679) | 0.537 |
| WNVG-degree | ResNet-50 | 0.600 (0.042) | 0.599 (0.529-0.667) | 0.542 |

How to read it: AUC 0.5 is chance. Every model is above chance (the lower CI bounds are above 0.5) but only modestly, and balanced
accuracy is only 0.54-0.58. Combining the three signals scores slightly higher than any single signal, but the confidence
intervals overlap, so this is a hint, not a proven improvement. ViT-B/16 was not better than ResNet-50 here. The WNVG-degree-only
run used ResNet-50 only.

The raw result CSVs live on my Google Drive and are not in this repository; this table is copied from them.

## Pipeline

All scripts were written for Google Colab with data and intermediate files on Google Drive
(`DRIVE_BASE = /content/drive/MyDrive/EEG_Pipeline_Project`); change the paths at the top of each file to run elsewhere.
They are resumable: finished recordings, channels and folds are skipped.

| Step | Script | What it does |
| :--- | :--- | :--- |
| 1 | `src/01_preprocess_epochs.py` | Common channels, average re-reference, 0.5-45 Hz band-pass, resample to 128 Hz, ICA eye-artefact removal, 10 s epochs; recordings under 2 min dropped. Each recording saved atomically as its own `.npz`. |
| 2 | `src/02_vfr_single_channel_demo.py` | Paper-style VFR: pool 1280 samples to 64 values, weighted natural visibility graph, Laplacian eigendecomposition, windowed graph Fourier transform, 64 x 64 image. |
| 3 | `src/03_inspect_data.py`, `src/04_show_preprocessing_steps.py` | Look at the data before training: group counts, PSDs, example images, simple-feature baselines, every preprocessing step on one real recording. |
| 4 | `src/05_make_vfr_9_graph_models.py`, `src/06_rank_9_models_resnet_vit.py` | 9 graph-signal models (NVG / WNVG / HVG x max / min / avg), ranked with ResNet-50 and a ViT under identical person-wise CV. |
| 5 | `src/07_make_vfr_all_channels.py`, `src/08_screen_channels.py` | Images for all 60 channels; channels screened with a small CNN **inside dataset A only**, so dataset B never influences the choice. |
| 6 | `src/09_final_models_cross_dataset.py` | ResNet-50, ViT-B/16 and their ensemble, train on A and test on B (the run whose AUC of 1.000 exposed the leak). |
| 7 | `src/10_diagnose_shortcut.py`, `src/11_find_duplicates.py` | Diagnose the leak and write the de-duplicated people list. |
| 8 | `src/12_make_connectivity_vfr.py`, `src/13_train_connectivity_cv.py` | Connectivity VFR images and person-wise 5-fold CV with ImageNet-pretrained ResNet-50 and ViT-B/16 (224 x 224 input) plus their ensemble. |

`Parkinson_pipeline_colab.ipynb` is the original Colab notebook the scripts were taken from (it also contains a small pilot
download of 5 participants per dataset used to check the file formats).

## Limitations

- Only 311 people, and the datasets are from different labs, so lab and recording-setup differences can be confused with disease.
- The group label is read from `participants.tsv` columns by string matching (`PD`, `Parkinson`); check it against the dataset
  documentation if you reuse it.
- About 65% of people are PD, so balanced accuracy and AUC are used instead of plain accuracy.
- The deduplication thresholds (`EXACT_DIST`, `CORR_MIN`, `MIN_FRAC`) were chosen by inspecting the data, and I did not
  verify the matches against the datasets' own subject records.
- The confidence interval comes from resampling people, so it ignores variation from training randomness (single seed).
- This is a research reproduction, not a diagnostic tool.

## Setup

```bash
pip install -r requirements.txt   # a GPU is needed for steps 4-8
```

## Credits

Method: S. Anuraj and A. Menon, IEEE Sensors Journal, 2025 (visibility-graph vertex-frequency representation of EEG).
Data: OpenNeuro datasets `ds008768` and `ds004584`; please follow their licences and citation requests.
This repository is an independent implementation, not the authors' code.
