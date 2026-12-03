"""
Subject-independent evaluation of CAST-CSSL (main result of the paper).

Group K-Fold on participants (K = 3). In every fold:
- CAST-CSSL is pretrained only on the unlabelled EEG of the training participants
- the encoder is frozen and each recording is summarised by averaging K random crops
- the logistic-regression probe is fitted on the training participants and tested
  on the held-out ones; stage kNN is computed on the subject-stage embeddings

Reported: all folds, mean +/- SD, pooled out-of-fold results, subject-level
bootstrap CIs (fold mean and pooled) and a label-permutation test, where the
resilience labels are permuted within each fold and the probe is re-fitted
(the encoder is not retrained, pretraining never sees the labels).
"""
import os
import json
import argparse
import yaml

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from src.io import build_table_eeg, merge_labels, infer_numeric_cols_from_csv, save_json
from src.model import Encoder, Projector
from src.train_ssl import train_castcssl
from src.embed import build_subject_tables
from src.probe import stage_knn_emergence
from src.metrics import binary_metrics
from src.viz import save_confusion
from cache_memmap import convert_csv_to_f32

def make_train_cfg(cfg: dict) -> dict:
    tcfg = cfg["train"]
    wcfg = cfg["windowing"]
    return {
        "seed": tcfg["seed"],
        "fs": wcfg["fs"],
        "win_seconds": wcfg["win_seconds"],
        "stride_seconds": wcfg["stride_seconds"],
        "epochs": tcfg["epochs"],
        "steps_per_epoch": tcfg["steps_per_epoch"],
        "batch_size": tcfg["batch_size"],
        "temperature": tcfg["temperature"],
        "lambda_temporal": tcfg["lambda_temporal"],
        "p_stage_positive": cfg["pair_sampling"]["p_stage_positive"],
        "lr": tcfg["lr"],
        "weight_decay": tcfg["weight_decay"],
        "grad_clip": tcfg.get("grad_clip", 1.0),
        "aug": cfg["augment"],
    }

def fit_probe(train_subj: pd.DataFrame, test_subj: pd.DataFrame, y_train=None):
    # same probe as src/probe.py, but we keep the predictions for pooling and permutations
    feat_cols = [c for c in train_subj.columns if c.startswith("e")]
    Xtr = train_subj[feat_cols].to_numpy()
    Xte = test_subj[feat_cols].to_numpy()
    ytr = train_subj["label"].to_numpy().astype(int) if y_train is None else y_train

    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    clf.fit(sc.transform(Xtr), ytr)
    Xte2 = sc.transform(Xte)
    return clf.predict(Xte2), clf.predict_proba(Xte2)[:, 1]

# fast versions for the bootstrap loop (high resilience = 1)
def _acc(y, yhat):
    return float(np.mean(y == yhat))

def _bal_acc(y, yhat):
    recalls = [np.mean(yhat[y == c] == c) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(recalls))

def _f1(y, yhat):
    tp = np.sum((y == 1) & (yhat == 1))
    fp = np.sum((y == 0) & (yhat == 1))
    fn = np.sum((y == 1) & (yhat == 0))
    return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

METRICS = {"acc": _acc, "bal_acc": _bal_acc, "f1": _f1}

def bootstrap_ci(oof: pd.DataFrame, n_boot: int, rng) -> dict:
    folds = [(g["label"].to_numpy(), g["pred"].to_numpy()) for _, g in oof.groupby("fold")]
    y_all = oof["label"].to_numpy()
    p_all = oof["pred"].to_numpy()

    draws = {m: {"fold_mean": [], "pooled": []} for m in METRICS}
    for _ in range(n_boot):
        # fold mean: resample participants within each fold
        idx_f = [rng.integers(0, len(y), len(y)) for y, _ in folds]
        # pooled: resample all participants
        idx_p = rng.integers(0, len(y_all), len(y_all))
        for m, fn in METRICS.items():
            draws[m]["fold_mean"].append(np.mean([fn(y[i], p[i]) for (y, p), i in zip(folds, idx_f)]))
            draws[m]["pooled"].append(fn(y_all[idx_p], p_all[idx_p]))

    return {m: {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in d.items()}
            for m, d in draws.items()}

def permutation_test(fold_data: list, observed: float, n_perm: int, rng):
    null = []
    for _ in range(n_perm):
        accs = []
        for train_subj, test_subj in fold_data:
            ytr = rng.permutation(train_subj["label"].to_numpy().astype(int))
            yhat, _ = fit_probe(train_subj, test_subj, y_train=ytr)
            accs.append(np.mean(yhat == test_subj["label"].to_numpy().astype(int)))
        null.append(np.mean(accs))
    null = np.asarray(null)
    p = (1 + np.sum(null >= observed)) / (1 + n_perm)
    return float(p), null

def main(cfg: dict) -> None:
    paths = cfg["paths"]
    out_dir = paths["out_dir"]
    run_name = paths["run_name"]
    ecfg = cfg["eval"]
    os.makedirs(out_dir, exist_ok=True)

    tbl = build_table_eeg(paths["dataset_root"], eeg_filename=cfg["data"]["eeg_filename"])
    tbl = merge_labels(tbl, paths["labels_csv"])

    cols_json = os.path.join(out_dir, f"{run_name}_eeg_cols.json")
    if os.path.exists(cols_json):
        with open(cols_json, "r") as f:
            eeg_cols = json.load(f)
    else:
        eeg_cols = infer_numeric_cols_from_csv(tbl.iloc[0]["eeg_path"])

    # memmaps are skipped if cache_memmap.py has already created them
    for p in tbl["eeg_path"]:
        convert_csv_to_f32(p, eeg_cols)

    n_subj = tbl["sid"].nunique()
    print(f"➡️ {len(tbl)} recordings, {n_subj} participants, {len(eeg_cols)} channels")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("✅ device:", device)

    mcfg = cfg["model"]
    wcfg = cfg["windowing"]
    train_cfg = make_train_cfg(cfg)
    stage_order = cfg["data"]["stage_order"]

    gkf = GroupKFold(n_splits=ecfg["n_splits"])
    fold_rows, oof, fold_data = [], [], []

    for k, (tr_idx, te_idx) in enumerate(gkf.split(tbl, groups=tbl["sid"]), start=1):
        train_tbl = tbl.iloc[tr_idx].reset_index(drop=True)
        test_tbl = tbl.iloc[te_idx].reset_index(drop=True)
        print(f"\n===== Fold {k}: {train_tbl['sid'].nunique()} train / {test_tbl['sid'].nunique()} test participants =====")

        enc = Encoder(
            in_ch=len(eeg_cols),
            d_model=mcfg["d_model"],
            gru_hidden=mcfg["gru_hidden"],
            attn_heads=mcfg["attn_heads"],
            emb_dim=mcfg["emb_dim"],
            dropout=mcfg["dropout"],
        ).to(device)
        proj = Projector(emb_dim=mcfg["emb_dim"], proj_dim=mcfg["proj_dim"]).to(device)

        # pretraining sees only the training participants, and no labels
        mean, std = train_castcssl(enc, proj, train_tbl, stage_order, train_cfg, out_dir, f"{run_name}_cv{k}")
        enc.eval()

        np.random.seed(ecfg["seed"] + k)  # fixes the random crops
        train_subj, train_ss = build_subject_tables(enc, train_tbl, mean, std, wcfg["fs"], wcfg["win_seconds"],
                                                    n_windows=ecfg["n_crops"], device=str(device))
        test_subj, test_ss = build_subject_tables(enc, test_tbl, mean, std, wcfg["fs"], wcfg["win_seconds"],
                                                  n_windows=ecfg["n_crops"], device=str(device))
        train_subj.to_csv(os.path.join(out_dir, f"{run_name}_cv{k}_train_subject_mean.csv"), index=False)
        test_subj.to_csv(os.path.join(out_dir, f"{run_name}_cv{k}_test_subject_mean.csv"), index=False)

        yhat, yprob = fit_probe(train_subj, test_subj)
        yte = test_subj["label"].to_numpy().astype(int)
        m = binary_metrics(yte, yhat, yprob)
        tn, fp, fn, tp = m["cm"].ravel()
        knn = stage_knn_emergence(train_ss, test_ss, k=ecfg["knn_k"])

        fold_rows.append({
            "fold": k, "n": len(yte), "n_high": int(yte.sum()), "n_low": int(len(yte) - yte.sum()),
            "TP": int(tp), "FN": int(fn), "TN": int(tn), "FP": int(fp),
            "acc": m["acc"], "bal_acc": m["bal_acc"], "f1": m["f1"], "auc": m["auc"],
            "stage_knn": float("nan") if knn is None else knn,
        })
        for i in range(len(yte)):
            oof.append({"fold": k, "subject": test_subj["subject"].iloc[i], "sid": int(test_subj["sid"].iloc[i]),
                        "label": int(yte[i]), "pred": int(yhat[i]), "prob_high": float(yprob[i])})
        fold_data.append((train_subj, test_subj))
        print(fold_rows[-1])

    folds = pd.DataFrame(fold_rows)
    oof = pd.DataFrame(oof)
    folds.to_csv(os.path.join(out_dir, f"{run_name}_cv_folds.csv"), index=False)
    oof.to_csv(os.path.join(out_dir, f"{run_name}_cv_oof_predictions.csv"), index=False)

    pooled = binary_metrics(oof["label"], oof["pred"], oof["prob_high"])
    save_confusion(pooled["cm"], labels=["Low", "High"],
                   out_path=os.path.join(out_dir, f"{run_name}_cm_cv_pooled.png"),
                   title="Resilience probe, pooled out-of-fold")

    rng = np.random.default_rng(ecfg["seed"])
    print(f"\n➡️ Bootstrap ({ecfg['n_bootstrap']} subject-level resamples)...")
    ci = bootstrap_ci(oof, ecfg["n_bootstrap"], rng)
    observed = float(folds["acc"].mean())
    print(f"➡️ Label-permutation test ({ecfg['n_permutations']} permutations)...")
    p_perm, null = permutation_test(fold_data, observed, ecfg["n_permutations"], rng)
    np.save(os.path.join(out_dir, f"{run_name}_cv_permutation_null.npy"), null)

    summary = {
        "folds": ecfg["n_splits"],
        "test_participants_per_fold": folds["n"].tolist(),
        "mean": {c: float(folds[c].mean()) for c in ["acc", "bal_acc", "f1", "auc", "stage_knn"]},
        "sd": {c: float(folds[c].std(ddof=1)) for c in ["acc", "bal_acc", "f1", "auc", "stage_knn"]},
        "pooled": {k: v for k, v in pooled.items() if k != "cm"},
        "ci95": ci,
        "permutation": {"statistic": "mean fold accuracy", "observed": observed,
                        "n_permutations": ecfg["n_permutations"], "p": p_perm},
    }
    save_json(os.path.join(out_dir, f"{run_name}_cv_summary.json"), summary)

    pct = lambda x: f"{100 * x:.1f}"
    print("\nFold   n (H/L)    TP/FN/TN/FP   Acc    Bal-Acc  F1     AUC    Stage kNN")
    for _, r in folds.iterrows():
        print(f"{int(r.fold):<6} {int(r.n):>2} ({int(r.n_high)}/{int(r.n_low)})   "
              f"{int(r.TP)}/{int(r.FN)}/{int(r.TN)}/{int(r.FP)}       {pct(r.acc):<6} {pct(r.bal_acc):<8} "
              f"{pct(r.f1):<6} {r.auc:.2f}   {pct(r.stage_knn)}")
    mu, sd = summary["mean"], summary["sd"]
    print(f"Mean +/- SD           {pct(mu['acc'])} +/- {pct(sd['acc'])}   bal-acc {pct(mu['bal_acc'])} +/- {pct(sd['bal_acc'])}"
          f"   F1 {pct(mu['f1'])} +/- {pct(sd['f1'])}   stage kNN {pct(mu['stage_knn'])}")
    print(f"95% CI (fold mean)    acc {pct(ci['acc']['fold_mean'][0])}-{pct(ci['acc']['fold_mean'][1])}")
    print(f"Pooled ({len(oof)} subj.)     acc {pct(pooled['acc'])} (95% CI {pct(ci['acc']['pooled'][0])}-{pct(ci['acc']['pooled'][1])})"
          f"   AUC {pooled['auc']:.2f}")
    print(f"Permutation test      p = {p_perm:.3f}")
    print("✅ Saved:", os.path.join(out_dir, f"{run_name}_cv_summary.json"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    main(cfg)
