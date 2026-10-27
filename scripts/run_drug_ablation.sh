#!/usr/bin/env bash
# Drug-fusion ablation queue (iter6): GCN-only and gated GCN + Uni-Mol, against the
# ChemBERTa baseline that already exists as the esm2 seed-42 runs of the encoder
# ablation (copied into the summary as arm "chemberta", never rerun here).
#
# One run at a time on the GPU. Everything except DRUG.FUSION is identical to those
# ESM-2 baseline runs: configs/CMA.yaml, seed 42, MAX_EPOCH 100, PROTEIN.ENCODER esm2,
# the same split files under datasets/ (never regenerated). unimol_gated also sets
# DRUG.UNIMOL_MISSING zeros.
# A crashed run is logged and the queue moves on; an existing output folder is
# never overwritten (the run is skipped). After each run extra checkpoints are
# deleted (best_model.pth is kept) and a row goes into result/drug_ablation_summary.csv.
#
# unimol_gated needs cache/unimol_heavy (scripts/precompute_unimol_heavy.py, then
# scripts/verify_unimol_alignment.py) before the queue starts.
#
#   tmux new-session -d -s <name> "bash scripts/run_drug_ablation.sh"
#
# Progress: logs/drug_ablation_queue.log (one line per run event),
#           logs/drug_<data>_<split>_<arm>.log (full training log).

set -u
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-$HOME/nisarg/CMA-DTI/cmadti_env/bin/python}   # main repo's training env
CFG=configs/CMA.yaml
SEED=42                                   # = SOLVER.SEED in configs/CMA.yaml
MAX_EPOCH=100                             # = SOLVER.MAX_EPOCH in configs/CMA.yaml
ESM_PATH=facebook/esm2_t33_650M_UR50D
CHEMBERTA_PATH=./chemberta_model          # main.py requires it; unused by both arms
QUEUE_LOG=logs/drug_ablation_queue.log
SUMMARY=result/drug_ablation_summary.csv
# ChemBERTa baseline = esm2 seed-42 rows of the encoder ablation (main repo)
BASELINE_SUMMARY=${BASELINE_SUMMARY:-$HOME/nisarg/CMA-DTI/result/encoder_ablation_summary.csv}

# dataset split arm, in execution order
RUNS=(
  "biosnap random gcn_only"         "biosnap random unimol_gated"
  "bindingdb random gcn_only"       "bindingdb random unimol_gated"
  "biosnap cold_protein gcn_only"   "biosnap cold_protein unimol_gated"
  "bindingdb cold_protein gcn_only" "bindingdb cold_protein unimol_gated"
  "biosnap cold_drug gcn_only"      "biosnap cold_drug unimol_gated"
  "bindingdb cold_drug gcn_only"    "bindingdb cold_drug unimol_gated"
)

mkdir -p logs result
note() { echo "$(date '+%F %T') $*" | tee -a "$QUEUE_LOG"; }
summary() { "$PYTHON" scripts/ablation_summary.py --summary "$SUMMARY" "$@"; }

# Copy the baseline rows in once (idempotent: skipped when chemberta rows exist).
"$PYTHON" - "$BASELINE_SUMMARY" "$SUMMARY" "$SEED" <<'EOF' 2>&1 | tee -a "$QUEUE_LOG"
import sys
sys.path.insert(0, "scripts")
from ablation_summary import derive_flags, read_rows, write_rows
baseline_path, summary_path, seed = sys.argv[1:]
rows = read_rows(summary_path)
if any(r["arm"] == "chemberta" for r in rows):
    print("baseline: chemberta rows already in summary")
    sys.exit(0)
base = [dict(r, arm="chemberta", flags="", note="esm2 seed42 row of encoder_ablation_summary.csv")
        for r in read_rows(baseline_path)
        if r["arm"] == "esm2" and r["seed"] == seed and r["status"] == "ok"]
rows = base + rows
derive_flags(rows)
write_rows(summary_path, rows)
print(f"baseline: added {len(base)} chemberta rows from {baseline_path}")
EOF

note "queue start: ${#RUNS[@]} runs, seed $SEED, git $(git rev-parse --short HEAD)"
for entry in "${RUNS[@]}"; do
  read -r data split arm <<<"$entry"
  out="result/${data}_${split}_${arm}/seed${SEED}"
  log="logs/drug_${data}_${split}_${arm}.log"
  # 42 SMILES have no Uni-Mol record (>256 atoms, unsupported element, deuterium,
  # single ion; see unimol_missing.csv): they get an all-zero Uni-Mol view.
  arm_opts=""
  [ "$arm" = unimol_gated ] && arm_opts="DRUG.UNIMOL_MISSING zeros"

  if [ -e "$out" ]; then
    note "SKIP $data $split $arm: $out already exists (not overwritten)"
    continue
  fi

  note "START $data $split $arm -> $out"
  start=$(date +%s)
  "$PYTHON" main.py --cfg "$CFG" --data "$data" --split "$split" \
      --esm_path "$ESM_PATH" --chemberta_path "$CHEMBERTA_PATH" --output_dir "$out" \
      SOLVER.SEED "$SEED" SOLVER.MAX_EPOCH "$MAX_EPOCH" \
      PROTEIN.ENCODER esm2 DRUG.FUSION "$arm" $arm_opts \
      >"$log" 2>&1
  status=$?
  runtime=$(( $(date +%s) - start ))

  if [ $status -eq 0 ] && [ -f "$out/result_metrics.pt" ]; then
    find "$out" -maxdepth 1 -name '*.pth' ! -name 'best_model.pth' -delete
    note "DONE $data $split $arm in $((runtime / 60)) min"
    summary append --run-dir "$out" --dataset "$data" --split "$split" --arm "$arm" \
        --seed "$SEED" --runtime-s "$runtime" 2>&1 | tee -a "$QUEUE_LOG"
  else
    note "CRASH $data $split $arm (exit $status after $((runtime / 60)) min), see $log"
    summary append --run-dir "$out" --dataset "$data" --split "$split" --arm "$arm" \
        --seed "$SEED" --runtime-s "$runtime" --status crashed \
        --note "exit $status; see $log" 2>&1 | tee -a "$QUEUE_LOG"
  fi
done
note "queue finished"
summary report 2>&1 | tee -a "$QUEUE_LOG"
