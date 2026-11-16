"""Per-run evaluation metrics from a per-pair test CSV.

    within-protein AUROC : proteins with >= 1 positive, >= 1 negative and >= 4 test pairs in
                           total; AUROC of each protein's own test pairs; mean weighted by that
                           protein's number of test pairs. The >= 4 filter is what reproduces
                           the residual reference values (0.8735/310, 0.7806/268, 0.8082/406).
    protein-prior AUROC  : each test pair scored by its protein's positive rate in TRAIN
                           (global train rate for proteins absent from train); AUROC
    ECE                  : 10 equal-width probability bins, sum_b |B|/N * |acc_b - conf_b|

Usable as a module (compute_metrics) or a CLI:
    python scripts/rank_metrics.py --pred <csv> --train datasets/biosnap/<split>/train.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


WITHIN_PROTEIN_MIN_PAIRS = 4


def within_protein_auroc(label, prob, protein, min_pairs=WITHIN_PROTEIN_MIN_PAIRS):
    df = pd.DataFrame({"y": np.asarray(label).astype(int), "p": np.asarray(prob, dtype=float),
                       "g": np.asarray(protein)})
    aucs, weights = [], []
    for _, grp in df.groupby("g", sort=False):
        n_pos = int(grp.y.sum())
        if 0 < n_pos < len(grp) and len(grp) >= min_pairs:
            aucs.append(roc_auc_score(grp.y, grp.p))
            weights.append(len(grp))
    return float(np.average(aucs, weights=weights)), len(aucs)


def protein_prior_auroc(label, protein, train_df, train_protein_col="Protein", train_label_col="Y"):
    rate = train_df.groupby(train_protein_col)[train_label_col].mean()
    global_rate = float(train_df[train_label_col].mean())
    prior = pd.Series(np.asarray(protein)).map(rate).fillna(global_rate).to_numpy()
    return float(roc_auc_score(np.asarray(label).astype(int), prior))


def ece(label, prob, n_bins=10):
    y = np.asarray(label).astype(float)
    p = np.asarray(prob, dtype=float)
    # equal-width bins on [0, 1]; p == 1.0 goes in the last bin
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return float(total)


def compute_metrics(pred_df, train_df, label="label", prob="prob", seq="sequence"):
    wp, n_prot = within_protein_auroc(pred_df[label], pred_df[prob], pred_df[seq])
    return {
        "auroc": float(roc_auc_score(pred_df[label], pred_df[prob])),
        "auprc": float(average_precision_score(pred_df[label], pred_df[prob])),
        "within_protein_auroc": wp,
        "within_protein_n": n_prot,
        "protein_prior_auroc": protein_prior_auroc(pred_df[label], pred_df[seq], train_df),
        "ece": ece(pred_df[label], pred_df[prob]),
        "n_pairs": len(pred_df),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="per-pair test CSV (label, prob, sequence columns)")
    ap.add_argument("--train", required=True, help="train.csv of the same split (SMILES, Protein, Y)")
    a = ap.parse_args()
    for k, v in compute_metrics(pd.read_csv(a.pred), pd.read_csv(a.train)).items():
        print(f"{k:22s} {v:.4f}" if isinstance(v, float) else f"{k:22s} {v}")
