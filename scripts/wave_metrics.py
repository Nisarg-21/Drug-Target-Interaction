#!/usr/bin/env python3
"""Per-seed metrics for the protein_cluster structure experiment.

Reads each arm's test_predictions.csv for one seed and reports, on the eligible
test targets:

  within-target average precision   mean over targets of AP computed inside that
                                    target's own pairs. This is the primary
                                    metric: it asks "for this target, are its
                                    actives ranked above its inactives", which is
                                    the question a screening campaign asks, and
                                    it is immune to the val/test prevalence gap
                                    because no threshold is involved.
  pooled AUROC / AP                 over all test pairs at once, for continuity
                                    with the numbers the trainer prints.

Eligibility is computed from the predictions themselves: primary >=5 positives
AND >=5 negatives (82 targets), secondary >=3/>=3 (117), so the conclusion can be
checked for stability to the cutoff. Each set is also reported restricted to
targets with real 3Di (structure_coverage > 0), which is the verified subset.

The saprot_full - saprot_masked contrast is paired per target: the two arms see
the same targets and the same pairs, so the per-target difference removes
target difficulty, which otherwise dominates the spread.

    python scripts/wave_metrics.py --seed 42
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

RESULT_ROOT = "result"
ARMS = ("saprot_full", "saprot_masked", "esm2", "ligand_only")
ELIGIBILITY = (("primary 5/5", 5), ("secondary 3/3", 3))


def run_dir(arm, seed):
    return os.path.join(RESULT_ROOT, f"bindingdb_protein_cluster_{arm}", f"seed{seed}")


def load_arm(arm, seed):
    path = os.path.join(run_dir(arm, seed), "test_predictions.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    need = {"protein_id", "label", "prob", "structure_coverage"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"{path} lacks columns {sorted(missing)}")
    return df


def per_target_ap(df, min_count, structured_only):
    """target -> AP within that target. Only targets with >= min_count of BOTH
    classes are scored; AP is undefined without positives and meaningless
    without negatives."""
    out = {}
    for pid, g in df.groupby("protein_id"):
        n_pos = int((g.label == 1).sum())
        n_neg = int((g.label == 0).sum())
        if n_pos < min_count or n_neg < min_count:
            continue
        if structured_only and not (g["structure_coverage"].fillna(0) > 0).all():
            continue
        out[pid] = average_precision_score(g.label.values, g.prob.values)
    return out


def summarise(df):
    rows = {}
    for label, cutoff in ELIGIBILITY:
        for structured in (False, True):
            ap = per_target_ap(df, cutoff, structured)
            key = (label, "verified-structure" if structured else "all eligible")
            rows[key] = (len(ap), float(np.mean(list(ap.values()))) if ap else float("nan"), ap)
    return rows


def fmt(x, nd=4):
    return "   n/a " if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args()

    loaded, absent = {}, []
    for arm in args.arms:
        df = load_arm(arm, args.seed)
        if df is None:
            absent.append(arm)
        else:
            loaded[arm] = df

    print("=" * 78)
    print(f"protein_cluster wave metrics - seed {args.seed}")
    print("=" * 78)
    if absent:
        print(f"NOT PRESENT (run absent or unfinished): {', '.join(absent)}")
    if not loaded:
        raise SystemExit("no arm produced test_predictions.csv for this seed")

    summaries = {arm: summarise(df) for arm, df in loaded.items()}

    print("\n[within-target average precision]  mean over targets, higher is better")
    header = f"  {'arm':<15s}"
    keys = [(lab, scope) for lab, _ in ELIGIBILITY
            for scope in ("all eligible", "verified-structure")]
    for lab, scope in keys:
        header += f"{lab.split()[0][:4]}/{scope.split('-')[0][:4]}".rjust(17)
    print(header)
    print("  " + "-" * 85)
    for arm in args.arms:
        if arm not in summaries:
            continue
        line = f"  {arm:<15s}"
        for key in keys:
            n, mean, _ = summaries[arm][key]
            line += f"{fmt(mean)} (n={n:3d})".rjust(17)
        print(line)
    print("\n  column key: <eligibility>/<subset>; prim=>=5 pos & >=5 neg, "
          "seco=>=3/>=3; all=every eligible target, veri=real 3Di only")

    print("\n[pooled over all test pairs]")
    print(f"  {'arm':<15s} {'AUROC':>9s} {'AP':>9s} {'pairs':>8s} {'targets':>8s} {'pos_rate':>9s}")
    for arm in args.arms:
        if arm not in loaded:
            continue
        d = loaded[arm]
        print(f"  {arm:<15s} {roc_auc_score(d.label, d.prob):9.4f} "
              f"{average_precision_score(d.label, d.prob):9.4f} "
              f"{len(d):8d} {d.protein_id.nunique():8d} {d.label.mean():9.4f}")

    # --- paired contrast
    if "saprot_full" in summaries and "saprot_masked" in summaries:
        print("\n[paired saprot_full - saprot_masked, per target]")
        print(f"  {'set':<34s} {'n':>4s} {'mean diff':>10s} {'sem':>8s} "
              f"{'median':>8s} {'full>mask':>10s}")
        for key in keys:
            _, _, a = summaries["saprot_full"][key]
            _, _, b = summaries["saprot_masked"][key]
            shared = sorted(set(a) & set(b))
            if not shared:
                continue
            d = np.array([a[p] - b[p] for p in shared])
            sem = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
            label = f"{key[0]} / {key[1]}"
            print(f"  {label:<34s} {len(d):4d} {d.mean():+10.4f} {sem:8.4f} "
                  f"{np.median(d):+8.4f} {int((d > 0).sum()):5d}/{len(d):<4d}")
        try:
            from scipy.stats import wilcoxon
            _, _, a = summaries["saprot_full"][keys[0]]
            _, _, b = summaries["saprot_masked"][keys[0]]
            shared = sorted(set(a) & set(b))
            d = np.array([a[p] - b[p] for p in shared])
            if len(d) > 1 and np.any(d != 0):
                stat, p = wilcoxon(d)
                print(f"\n  Wilcoxon signed-rank on {keys[0][0]}/{keys[0][1]} "
                      f"(n={len(d)}): statistic={stat:.1f}, p={p:.4g}")
        except ImportError:
            print("\n  (scipy not available; skipped the signed-rank test)")
        print("  Paired because both arms score the same targets on the same pairs:\n"
              "  the unpaired spread is dominated by how hard each target is.")

    for arm in args.arms:
        prov = os.path.join(run_dir(arm, args.seed), "run_provenance.json")
        if os.path.exists(prov):
            import json
            p = json.load(open(prov))
            print(f"\n  {arm}: commit {p['git_commit'][:9]}"
                  f"{' DIRTY' if p['git_dirty'] else ''}, started {p['started']}")
    print()


if __name__ == "__main__":
    main()
