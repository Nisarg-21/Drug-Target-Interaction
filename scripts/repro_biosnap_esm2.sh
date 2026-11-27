#!/usr/bin/env bash
# Pipeline regression check: re-run the October BioSNAP/random/ESM-2 baseline on the
# current code and compare. The October run and a November re-run at commit 1e1f156
# both gave test AUROC 0.9107702107576829 at best epoch 33, so that number is a hard
# reference: anything else means something in the current tree changed training.
#
# The command below is the October one from scripts/run_encoder_ablation.sh verbatim
# (same cfg, same --esm_path HF id, same seed, same encoder); only --output_dir differs
# so nothing existing is overwritten.
#
# The GPU is shared with another user's work, so this waits for MIN_FREE_MIB before
# starting and never pre-empts anything.
set -u

cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-cmadti_env/bin/python}
MIN_FREE_MIB=${MIN_FREE_MIB:-8192}
GATE_RECHECK_S=${GATE_RECHECK_S:-300}
OUT=result/biosnap_random_esm2_repro_nov20/seed42
LOG=logs/repro_biosnap_random_esm2.log

REF_AUROC=0.9107702107576829
REF_EPOCH=33

mkdir -p logs
note() { echo "$(date -u '+%F %T') UTC  $*" | tee -a "$LOG"; }

free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

if [ -e "$OUT" ]; then
  note "ABORT: $OUT already exists; refusing to overwrite"
  exit 1
fi

note "reference: October AUROC $REF_AUROC at best epoch $REF_EPOCH"
note "commit under test: $(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo ' (+UNCOMMITTED)')"
note "waiting for >= ${MIN_FREE_MIB} MiB free GPU (shared machine; will not pre-empt)"

waited=0
while [ "$(free_mib)" -lt "$MIN_FREE_MIB" ]; do
  note "  waiting: $(free_mib) MiB free, need $MIN_FREE_MIB (waited $((waited / 60)) min so far)"
  sleep "$GATE_RECHECK_S"
  waited=$((waited + GATE_RECHECK_S))
done

note "GPU has $(free_mib) MiB free -> starting (October wall time was 232 min)"
start=$(date +%s)

"$PYTHON" main.py --cfg configs/CMA.yaml --data biosnap --split random \
    --esm_path facebook/esm2_t33_650M_UR50D --chemberta_path ./chemberta_model \
    --output_dir "$OUT" \
    SOLVER.SEED 42 PROTEIN.ENCODER esm2 >>"$LOG" 2>&1
status=$?
runtime=$(( ($(date +%s) - start) / 60 ))

if [ "$status" -ne 0 ]; then
  note "CRASH: exit $status after $runtime min"
  tail -n 20 "$LOG"
  exit "$status"
fi

note "finished in $runtime min"
note "$(grep -a '^Test at Best' "$LOG" | tail -1)"

"$PYTHON" - "$OUT" "$REF_AUROC" "$REF_EPOCH" <<'PY' | tee -a "$LOG"
import sys, torch
out, ref_auroc, ref_epoch = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
m = torch.load(f"{out}/result_metrics.pt", map_location="cpu", weights_only=False)
t = m["test_metrics"]
print("\n" + "=" * 70)
print("PIPELINE REGRESSION CHECK: BioSNAP / random / ESM-2 / seed 42")
print("=" * 70)
print(f"  {'metric':<12s} {'this run':>22s} {'October':>22s}")
print(f"  {'AUROC':<12s} {t['auroc']:>22.16f} {ref_auroc:>22.16f}")
print(f"  {'AUPRC':<12s} {t['auprc']:>22.16f} {0.9087344735496472:>22.16f}")
print(f"  {'F1':<12s} {t['F1']:>22.16f} {0.8475062791532113:>22.16f}")
print(f"  {'best epoch':<12s} {m['best_epoch']:>22d} {ref_epoch:>22d}")
exact = (t["auroc"] == ref_auroc) and (m["best_epoch"] == ref_epoch)
close = abs(t["auroc"] - ref_auroc) < 1e-4
print()
if exact:
    print("  VERDICT: EXACT MATCH - bit-identical AUROC and the same best epoch.")
    print("  The pipeline is unchanged; the protein_cluster result is a property of the split.")
elif close:
    print(f"  VERDICT: CLOSE but not bit-identical (delta {t['auroc']-ref_auroc:+.2e}).")
    print("  Training math is intact but some nondeterminism entered; investigate before concluding.")
else:
    print(f"  VERDICT: MISMATCH (delta {t['auroc']-ref_auroc:+.4f}). The pipeline REGRESSED.")
    print("  Do not attribute the protein_cluster result to the split until this is explained.")
PY
PY_STATUS=$?
note "comparison written to $LOG (exit $PY_STATUS)"
