# CAST-CSSL EEG (Condition-Aware Spatio-Temporal Contrastive SSL)

This repository reproduces the code used in our paper on **CAST-CSSL**, a condition-aware spatio-temporal contrastive self-supervised learning framework for EEG-based resilience modelling under **subject-independent** evaluation.

## What CAST-CSSL does
- Learns **stage/condition-discriminative** EEG embeddings from raw multichannel time series, with pairing designed to be robust to **inter-subject variability**.
- Uses a mixed positive-pair strategy:
  - **Stage-aware pairing** (prob. `p=0.6`): windows from different recordings but same stage.
  - **Temporal-continuity pairing** (prob. `1-p=0.4`): adjacent non-overlapping windows from the same recording.
- Encoder: **Spatial 1×1 Conv** → **Residual temporal Conv** → **BiGRU** → **Self-attention** → **Pooling** → **MLP embedding head**.
- Projection head: 2-layer MLP (SimCLR-style), used only during SSL pretraining.
- Downstream: freeze encoder, average multiple crops per recording and per subject, train a **Logistic Regression probe**.

## Dataset

The dataset used in this study is publicly available on Google Drive:

[Download Dataset](https://drive.google.com/drive/folders/1LwhkDZ7eg3fpuJ83ZkKS7vWtG21Hcpa9?usp=drive_link)

Expected layout (set the paths in `configs/cast_cssl.yaml`):
```
data/CAST_dataset/subject_XX/<stage>/preprocessed/eeg_clean.csv
data/resilience_labels.csv      # one row per participant: sid, label (1 = high, 0 = low)
```

## Repository structure
```
configs/cast_cssl.yaml     all settings (hyperparameters as in Table II of the paper)
configs/ablations.yaml     ablation runs
src/                       io, windowing, augment, model, losses, train_ssl, embed, probe, features, metrics, viz

build_tables.py            recording table, channel list and a 23/8 participant split
cache_memmap.py            eeg_clean.csv -> float32 memmap for fast window sampling
cross_validate.py          main result: Group 3-fold CV, bootstrap CIs, label-permutation test
train_ssl.py               CAST-CSSL pretraining on the training split
embedding.py               frozen-encoder embeddings (4 crops per recording)
prob_subject.py            resilience probe + stage kNN
probe_windows.py           window-level probe, confusion matrix and UMAP figures
supervised_baseline.py     handcrafted features + classical models
ablations.py               ablation runs on the same split
plots.py                   figures for the baselines and ablations
```

## Running
```
pip install -r requirements.txt

python build_tables.py --config configs/cast_cssl.yaml
python cache_memmap.py --config configs/cast_cssl.yaml

# subject-independent evaluation (pretraining is repeated inside every fold, on training participants only)
python cross_validate.py --config configs/cast_cssl.yaml

# single 23/8 split: pretraining, probes, handcrafted baselines and ablations
python train_ssl.py --config configs/cast_cssl.yaml
python embedding.py --config configs/cast_cssl.yaml
python prob_subject.py --config configs/cast_cssl.yaml
python supervised_baseline.py --config configs/cast_cssl.yaml
python ablations.py --config configs/cast_cssl.yaml
python plots.py --config configs/cast_cssl.yaml
```
All outputs (tables, checkpoints, figures, `castcssl_cv_summary.json`) are written to `results/`.
