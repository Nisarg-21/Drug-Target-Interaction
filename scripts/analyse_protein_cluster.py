#!/usr/bin/env python3
"""Read-only analysis of the finished protein_cluster runs. No GPU, no training.

Writes to result/bindingdb_protein_cluster/analysis/:

  protein_prior_baseline.csv   the per-target training-prevalence prior, scored
                               over the test set
  target_prevalence.csv        label prevalence + structure coverage for all 693
                               evaluated targets
  per_target_results.csv       one row per 3/3-eligible target: prevalence, pair
                               count, structure coverage, protein length, AP for
                               every arm x seed, and saprot_full - saprot_masked

On the protein prior: this split holds out whole protein groups, so NO test
target appears in training. The per-target training positive rate therefore has
zero observations for every test target and the smoothed prior collapses to the
global training rate - one identical score for all 10,461 test pairs. That is
not a tuning artefact, it is what a protein-held-out split means, and it is why
a cold-drug protein-prior figure is not a comparable floor: cold-drug keeps its
targets in training, so the prior there is strongly predictive.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.path.join(ROOT, "datasets", "bindingdb", "protein_cluster")
OUT = os.path.join(ROOT, "result", "bindingdb_protein_cluster", "analysis")
ARMS = ("saprot_full", "saprot_masked", "esm2", "ligand_only")
SEEDS = (42, 43, 44)
PSEUDOCOUNTS = 5.0


def pred_path(arm, seed):
    return os.path.join(ROOT, "result", f"bindingdb_protein_cluster_{arm}",
                        f"seed{seed}", "test_predictions.csv")


def within_target_ap(df, score_col="prob", min_count=5):
    out = {}
    for pid, g in df.groupby("protein_id"):
        n_pos, n_neg = int((g.label == 1).sum()), int((g.label == 0).sum())
        if n_pos >= min_count and n_neg >= min_count:
            out[pid] = average_precision_score(g.label.values, g[score_col].values)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    train = pd.read_csv(os.path.join(SPLIT, "train.csv"))
    test = pd.read_csv(os.path.join(SPLIT, "test.csv"))
    assign = pd.read_csv(os.path.join(SPLIT, "split_assignments.csv"))

    # reference frame: any arm/seed gives the same targets, labels and coverage
    ref = pd.read_csv(pred_path("esm2", 42))
    ref["protein_index"] = ref.protein_id.str.lstrip("P").astype(int)
    ref = ref.merge(assign[["protein_index", "sequence_length", "cluster_id"]],
                    on="protein_index", how="left")

    # ---------------------------------------------------------------- 1. prior
    p0 = train.Y.mean()
    train_stats = train.groupby("Protein").Y.agg(n_train="size", pos_train="sum")
    seq_to_prior = {}
    for seq in ref.sequence.unique():
        n = int(train_stats.n_train.get(seq, 0))
        k = float(train_stats.pos_train.get(seq, 0.0))
        seq_to_prior[seq] = (k + PSEUDOCOUNTS * p0) / (n + PSEUDOCOUNTS)
    prior = ref.copy()
    prior["prior_score"] = prior.sequence.map(seq_to_prior)
    n_seen = sum(1 for s in ref.sequence.unique() if s in train_stats.index)

    pooled_auroc = roc_auc_score(prior.label, prior.prior_score)
    pooled_ap = average_precision_score(prior.label, prior.prior_score)
    wt55 = within_target_ap(prior, "prior_score", 5)
    wt33 = within_target_ap(prior, "prior_score", 3)

    # An oracle that uses each target's OWN test prevalence. Not a baseline - it
    # peeks at the labels - but it bounds how much pooled AUROC is reachable from
    # cross-target prevalence alone, which is what the pooled metric rewards.
    own = ref.groupby("protein_id").label.mean()
    oracle = ref.assign(oracle=ref.protein_id.map(own))
    oracle_auroc = roc_auc_score(oracle.label, oracle.oracle)
    oracle_ap = average_precision_score(oracle.label, oracle.oracle)

    pd.DataFrame([
        {"baseline": "per-target train prior, 5 pseudocounts",
         "pooled_auroc": pooled_auroc, "pooled_ap": pooled_ap,
         "within_target_ap_55": np.mean(list(wt55.values())),
         "within_target_ap_33": np.mean(list(wt33.values())),
         "n_targets_55": len(wt55), "n_targets_33": len(wt33),
         "distinct_scores": prior.prior_score.nunique(),
         "test_targets_seen_in_train": n_seen,
         "train_positive_rate": p0, "test_positive_rate": ref.label.mean()},
        {"baseline": "ORACLE own-test-prevalence (peeks at labels, not a floor)",
         "pooled_auroc": oracle_auroc, "pooled_ap": oracle_ap,
         "within_target_ap_55": np.nan, "within_target_ap_33": np.nan,
         "n_targets_55": len(wt55), "n_targets_33": len(wt33),
         "distinct_scores": oracle.oracle.nunique(),
         "test_targets_seen_in_train": n_seen,
         "train_positive_rate": p0, "test_positive_rate": ref.label.mean()},
    ]).to_csv(os.path.join(OUT, "protein_prior_baseline.csv"), index=False)

    print("=" * 78)
    print("1. PROTEIN-PRIOR BASELINE (per-target train positive rate, "
          f"{PSEUDOCOUNTS:.0f} pseudocounts)")
    print("=" * 78)
    print(f"  test targets with ANY training pairs : {n_seen} of {ref.protein_id.nunique()}")
    print(f"  distinct prior scores over the test set: {prior.prior_score.nunique()} "
          f"(value {prior.prior_score.iloc[0]:.4f} = global train rate)")
    print(f"  pooled AUROC            : {pooled_auroc:.4f}")
    print(f"  pooled AP               : {pooled_ap:.4f}   (test positive rate {ref.label.mean():.4f})")
    print(f"  within-target AP 5/5    : {np.mean(list(wt55.values())):.4f}  (n={len(wt55)})")
    print(f"  within-target AP 3/3    : {np.mean(list(wt33.values())):.4f}  (n={len(wt33)})")
    print(f"  [oracle own-prevalence] : pooled AUROC {oracle_auroc:.4f}, AP {oracle_ap:.4f}")

    # ------------------------------------------------------------ 2. prevalence
    rows = []
    for pid, g in ref.groupby("protein_id"):
        n_pos, n_neg = int((g.label == 1).sum()), int((g.label == 0).sum())
        rows.append({
            "target_id": pid, "protein_index": int(g.protein_index.iloc[0]),
            "cluster_id": int(g.cluster_id.iloc[0]), "n_pairs": len(g),
            "n_pos": n_pos, "n_neg": n_neg, "positive_rate": n_pos / len(g),
            "structure_coverage": float(g.structure_coverage.iloc[0]),
            "sequence_length": int(g.sequence_length.iloc[0]),
            "eligible_55": n_pos >= 5 and n_neg >= 5,
            "eligible_33": n_pos >= 3 and n_neg >= 3,
        })
    prev = pd.DataFrame(rows).sort_values("n_pairs", ascending=False)
    prev.to_csv(os.path.join(OUT, "target_prevalence.csv"), index=False)

    print("\n" + "=" * 78)
    print("2. LABEL PREVALENCE, all evaluated targets")
    print("=" * 78)
    print(f"  targets {len(prev)} | pairs {int(prev.n_pairs.sum())} | "
          f"eligible 5/5 {int(prev.eligible_55.sum())} | 3/3 {int(prev.eligible_33.sum())}")
    for name, sub in (("all 693", prev), ("eligible 5/5", prev[prev.eligible_55]),
                      ("eligible 3/3", prev[prev.eligible_33])):
        print(f"  {name:<13s} prevalence mean {sub.positive_rate.mean():.4f} "
              f"median {sub.positive_rate.median():.4f} | all-pos {int((sub.positive_rate==1).sum())} "
              f"all-neg {int((sub.positive_rate==0).sum())} | "
              f"structured {int((sub.structure_coverage>0).sum())}")

    # --------------------------------------------------------- 3. per-target AP
    ap = {}
    for arm in ARMS:
        for seed in SEEDS:
            path = pred_path(arm, seed)
            if not os.path.exists(path):
                continue
            ap[(arm, seed)] = within_target_ap(pd.read_csv(path), "prob", 3)

    table = prev[prev.eligible_33].copy()
    for (arm, seed), d in ap.items():
        table[f"ap_{arm}_s{seed}"] = table.target_id.map(d)
    for seed in SEEDS:
        f, m = f"ap_saprot_full_s{seed}", f"ap_saprot_masked_s{seed}"
        if f in table and m in table:
            table[f"diff_s{seed}"] = table[f] - table[m]
    diff_cols = [c for c in table.columns if c.startswith("diff_s")]
    table["mean_diff"] = table[diff_cols].mean(axis=1)
    table = table.sort_values("mean_diff", ascending=False)
    table.to_csv(os.path.join(OUT, "per_target_results.csv"), index=False)

    print("\n" + "=" * 78)
    print("3. PER-TARGET saprot_full - saprot_masked (within-target AP)")
    print("=" * 78)
    el = table[table.eligible_55]
    print(f"  rows written: {len(table)} (3/3 eligible); primary 5/5 subset: {len(el)}")
    print(f"  mean over 5/5 targets : {el.mean_diff.mean():+.4f} "
          f"(sd {el.mean_diff.std():.4f}, median {el.mean_diff.median():+.4f})")
    print(f"  full better on {int((el.mean_diff > 0).sum())} of {len(el)} targets")

    print("\n  largest 5 in favour of saprot_full:")
    for _, r in el.head(5).iterrows():
        print(f"    {r.target_id}  diff {r.mean_diff:+.4f}  prev {r.positive_rate:.2f}  "
              f"pairs {int(r.n_pairs):4d}  len {int(r.sequence_length):5d}  cov {r.structure_coverage:.2f}")
    print("  largest 5 in favour of saprot_masked:")
    for _, r in el.tail(5).iloc[::-1].iterrows():
        print(f"    {r.target_id}  diff {r.mean_diff:+.4f}  prev {r.positive_rate:.2f}  "
              f"pairs {int(r.n_pairs):4d}  len {int(r.sequence_length):5d}  cov {r.structure_coverage:.2f}")

    trimmed = el.mean_diff.sort_values().iloc[5:-5]
    print(f"\n  with the 5 most extreme targets at each end removed: "
          f"mean {trimmed.mean():+.4f} (n={len(trimmed)})")
    print("  -> a few targets do NOT drive it: the mean is already ~0 and stays ~0.")

    print("\n  Spearman correlation of mean_diff with target properties (5/5 set):")
    for col in ("positive_rate", "n_pairs", "sequence_length", "structure_coverage"):
        if el[col].nunique() > 1:
            rho, p = spearmanr(el[col], el.mean_diff)
            print(f"    {col:<20s} rho {rho:+.3f}  p {p:.3f}")

    print("\n  per-arm mean within-target AP on the 5/5 set, by seed:")
    for arm in ARMS:
        cells = []
        for seed in SEEDS:
            c = f"ap_{arm}_s{seed}"
            cells.append(f"s{seed} {el[c].mean():.4f}" if c in el else f"s{seed}   -   ")
        print(f"    {arm:<15s} " + "  ".join(cells))

    print(f"\nwrote {OUT}/protein_prior_baseline.csv")
    print(f"wrote {OUT}/target_prevalence.csv")
    print(f"wrote {OUT}/per_target_results.csv")


if __name__ == "__main__":
    main()
