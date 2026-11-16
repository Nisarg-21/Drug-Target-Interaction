#!/usr/bin/env bash
# ablation-rank-loss: BioSNAP random / cold_drug / cold_protein with the within-protein
# ranking loss (RANK.USE True, LAMBDA 0.2), seed 42, 100 epochs, pairwise then listwise
# (listwise at TEMPERATURE 1.0). Everything else comes from configs/CMA.yaml +
# PROTEIN.ENCODER esm2, exactly as the *_esm2/seed42 baseline arm of
# scripts/run_encoder_ablation.sh.
#
#   tmux new-session -d -s rank_loss "bash scripts/run_rank_ablation.sh"
#
# Order: the complete pairwise set first, so it survives if the queue dies; then the three
# baseline (RANK.USE False) reruns, which are bit-identical to the October *_esm2/seed42 runs
# but now write test_predictions.csv; then listwise. Every run KEEPS its best_model.pth
# (nothing in this script deletes checkpoints). Each baseline rerun's test AUROC is checked
# against the stored October value and logged as MATCH / MISMATCH.
# Runs one at a time. Before each run it waits until the GPU has MIN_FREE_MIB free (the card
# is shared). An existing output folder is never overwritten (that run is skipped).
# Progress: logs/rank_ablation_queue.log; full logs: logs/rank_<loss>_biosnap_<split>.log

set -u
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-cmadti_env/bin/python}
CFG=configs/CMA.yaml
SEED=42
ESM_PATH=facebook/esm2_t33_650M_UR50D
CHEMBERTA_PATH=./chemberta_model
MIN_FREE_MIB=${MIN_FREE_MIB:-12000}     # one run peaks at ~9 GB; leave headroom
QUEUE_LOG=logs/rank_ablation_queue.log

# loss split, in execution order ("baseline" = RANK.USE False rerun of the esm2 arm)
RUNS=(
  "pairwise random" "pairwise cold_drug" "pairwise cold_protein"
  "baseline random" "baseline cold_drug" "baseline cold_protein"
  "listwise random" "listwise cold_drug" "listwise cold_protein"
)

mkdir -p logs
note() { echo "$(date '+%F %T') $*" | tee -a "$QUEUE_LOG"; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

note "queue start: ${#RUNS[@]} runs, git $(git rev-parse --short HEAD) $(git diff --quiet HEAD -- '*.py' || echo '(+uncommitted .py changes)')"
for entry in "${RUNS[@]}"; do
  read -r loss split <<<"$entry"
  if [ "$loss" = baseline ]; then
    out="result/biosnap_${split}_esm2_rerun/seed${SEED}"
    log="logs/rank_baseline_biosnap_${split}.log"
    extra_opts=""
  else
    out="result/rank_${loss}_biosnap_${split}/seed${SEED}"
    log="logs/rank_${loss}_biosnap_${split}.log"
    extra_opts="RANK.USE True RANK.LAMBDA 0.2 RANK.LOSS $loss RANK.TEMPERATURE 1.0"
  fi
  if [ -e "$out" ]; then
    note "SKIP $loss biosnap $split: $out already exists (not overwritten)"
    continue
  fi
  while [ "$(free_mib)" -lt "$MIN_FREE_MIB" ]; do
    note "WAIT $loss biosnap $split: only $(free_mib) MiB free (< $MIN_FREE_MIB), rechecking in 5 min"
    sleep 300
  done
  note "START $loss biosnap $split -> $out ($(free_mib) MiB free, $(df -h --output=avail result | tail -1 | tr -d ' ') disk free)"
  start=$(date +%s)
  "$PYTHON" main.py --cfg "$CFG" --data biosnap --split "$split" \
      --esm_path "$ESM_PATH" --chemberta_path "$CHEMBERTA_PATH" --output_dir "$out" \
      SOLVER.SEED "$SEED" PROTEIN.ENCODER esm2 $extra_opts 2>&1 | tee "$log"
  status=${PIPESTATUS[0]}
  runtime=$(( ($(date +%s) - start) / 60 ))
  if [ "$status" -eq 0 ] && [ -f "$out/result_metrics.pt" ] && [ -f "$out/test_predictions.csv" ]; then
    note "DONE $loss biosnap $split in $runtime min: $(grep -a '^Test at Best' "$log" | tail -1)"
    if [ "$loss" = baseline ]; then
      "$PYTHON" -c "
import torch
new = torch.load('$out/result_metrics.pt', map_location='cpu', weights_only=False)['test_metrics']
old = torch.load('result/biosnap_${split}_esm2/seed${SEED}/result_metrics.pt', map_location='cpu', weights_only=False)['test_metrics']
same = all(new[k] == old[k] for k in ('auroc', 'auprc', 'thred_optim', 'best_epoch', 'test_loss'))
print(f\"REPRO {'MATCH' if same else 'MISMATCH'} baseline biosnap $split: rerun auroc {new['auroc']!r} best_epoch {new['best_epoch']} vs October auroc {old['auroc']!r} best_epoch {old['best_epoch']}\")
" 2>&1 | tee -a "$QUEUE_LOG"
    fi
  else
    note "CRASH $loss biosnap $split (exit $status after $runtime min), see $log"
  fi
done
note "queue finished"
