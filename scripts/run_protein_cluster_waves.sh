#!/usr/bin/env bash
# Structure experiment on the protein_cluster split, ordered BY SEED: all arms at one
# seed run concurrently, then the next seed. Ordering this way means a partial queue
# still yields a complete, paired comparison at every seed it finished - ordering by
# arm would leave three seeds of saprot_full and nothing to compare them against.
#
#   wave 1  saprot_full s42  saprot_masked s42  esm2 s42
#   wave 2  saprot_full s43  saprot_masked s43  esm2 s43
#   wave 3  saprot_full s44  saprot_masked s44  esm2 s44
#   wave 4  ligand_only s42
#
# After each wave, scripts/wave_metrics.py prints that seed's table, so results arrive
# per seed instead of after the whole queue.
#
# Measured peaks (batch 64, longest-protein batches): esm2 6.45 GB reserved,
# saprot 3.92 GB. A full wave is ~14.3 GB. MIN_FREE_MIB gates each launch and
# LAUNCH_STAGGER_S lets an allocation appear before the next gate check, so the
# queue cannot pile three runs onto a GPU that someone else has filled.
set -u

cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-cmadti_env/bin/python}
CFG=configs/CMA.yaml
DATA=${DATA:-bindingdb}
SPLIT=${SPLIT:-protein_cluster}   # overridable so the queue logic can be dry-run safely
ESM_PATH=./esm2_model
CHEMBERTA_PATH=./chemberta_model
MIN_FREE_MIB=${MIN_FREE_MIB:-8000}        # esm2 arm peaks at ~6.45 GB reserved
MAX_CONCURRENT=${MAX_CONCURRENT:-3}
LAUNCH_STAGGER_S=${LAUNCH_STAGGER_S:-180}
GATE_RECHECK_S=${GATE_RECHECK_S:-300}
QUEUE_LOG=logs/protein_cluster_queue.log

mkdir -p logs

note() { echo "$(date '+%F %T') $*" | tee -a "$QUEUE_LOG"; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

# arm -> the config overrides that define it
arm_opts() {
  case "$1" in
    saprot_full)   echo "PROTEIN.ENCODER saprot PROTEIN.SAPROT_CACHE_DIR cache/saprot" ;;
    saprot_masked) echo "PROTEIN.ENCODER saprot PROTEIN.SAPROT_CACHE_DIR cache/saprot_masked" ;;
    esm2)          echo "PROTEIN.ENCODER esm2" ;;
    ligand_only)   echo "PROTEIN.ENCODER esm2 ABLATION.LIGAND_ONLY True" ;;
    *)             echo "UNKNOWN_ARM" ;;
  esac
}

# Sets the global LAUNCHED_PID rather than echoing it. Echoing would force the caller
# into $( ), which runs this in a subshell - the background job would then be the
# subshell's child, `wait` in the main shell would fail with 127 for every run, and the
# queue would neither detect completion nor actually wait before starting the next wave.
LAUNCHED_PID=""
launch() {            # launch <arm> <seed>; sets LAUNCHED_PID
  local arm=$1 seed=$2
  local out="result/${DATA}_${SPLIT}_${arm}/seed${seed}"
  local log="logs/pc_${arm}_seed${seed}.log"
  local opts
  opts=$(arm_opts "$arm")
  # shellcheck disable=SC2086
  nohup "$PYTHON" main.py --cfg "$CFG" --data "$DATA" --split "$SPLIT" \
      --esm_path "$ESM_PATH" --chemberta_path "$CHEMBERTA_PATH" --output_dir "$out" \
      SOLVER.SEED "$seed" $opts \
      >"$log" 2>&1 &
  LAUNCHED_PID=$!
}

check_run() {         # check_run <arm> <seed> <status>; 0 = ok
  local arm=$1 seed=$2 status=$3
  local out="result/${DATA}_${SPLIT}_${arm}/seed${seed}"
  local log="logs/pc_${arm}_seed${seed}.log"

  if grep -q "SaProt cache arms collide\|Refusing to run an arm that is not one\|IDENTICAL embeddings" "$log" 2>/dev/null; then
    note "GUARD-FIRED $arm seed$seed: the SaProt cache guard rejected this run -- see $log"
    return 1
  fi
  if [ "$status" -ne 0 ]; then
    note "CRASH $arm seed$seed (exit $status); last lines of $log:"
    tail -n 15 "$log" | sed 's/^/    /' | tee -a "$QUEUE_LOG"
    return 1
  fi
  if [ ! -f "$out/result_metrics.pt" ] || [ ! -f "$out/test_predictions.csv" ]; then
    note "INCOMPLETE $arm seed$seed: exited 0 but result_metrics.pt or test_predictions.csv is missing"
    return 1
  fi
  note "DONE $arm seed$seed: $(grep -a '^Test at Best' "$log" | tail -1 | cut -c1-200)"
  return 0
}

run_wave() {          # run_wave <seed> <arm>...
  local seed=$1; shift
  local arms=("$@")
  local pids=() names=()

  note "WAVE seed$seed START: ${arms[*]} (cap $MAX_CONCURRENT concurrent, gate ${MIN_FREE_MIB} MiB)"

  for arm in "${arms[@]}"; do
    local out="result/${DATA}_${SPLIT}_${arm}/seed${seed}"
    if [ -e "$out" ]; then
      note "SKIP $arm seed$seed: $out already exists (not overwritten)"
      continue
    fi
    if [ "${#pids[@]}" -ge "$MAX_CONCURRENT" ]; then
      note "WAIT $arm seed$seed: ${#pids[@]} already running, at the concurrency cap"
      wait "${pids[0]}"; pids=("${pids[@]:1}"); names=("${names[@]:1}")
    fi
    while [ "$(free_mib)" -lt "$MIN_FREE_MIB" ]; do
      note "WAIT $arm seed$seed: only $(free_mib) MiB free (< $MIN_FREE_MIB), rechecking in $((GATE_RECHECK_S / 60)) min"
      sleep "$GATE_RECHECK_S"
    done
    launch "$arm" "$seed"
    pids+=("$LAUNCHED_PID"); names+=("$arm")
    note "START $arm seed$seed -> $out (pid $LAUNCHED_PID, $(free_mib) MiB free, $(df -h --output=avail result | tail -1 | tr -d ' ') disk)"
    sleep "$LAUNCH_STAGGER_S"
  done

  local failures=0 launched=${#pids[@]}
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}"; local status=$?
    check_run "${names[$i]}" "$seed" "$status" || failures=$((failures + 1))
  done

  note "WAVE seed$seed COMPLETE: $((launched - failures))/$launched ok, $failures failed"

  local report="result/wave_metrics_seed${seed}.txt"
  if "$PYTHON" scripts/wave_metrics.py --seed "$seed" >"$report" 2>&1; then
    note "METRICS seed$seed -> $report"
    cat "$report" | tee -a "$QUEUE_LOG"
  else
    note "METRICS seed$seed FAILED; see $report"
    tail -n 20 "$report" | sed 's/^/    /' | tee -a "$QUEUE_LOG"
  fi

  if [ "$launched" -gt 0 ] && [ "$failures" -eq "$launched" ]; then
    note "ABORT: every run in wave seed$seed failed; later waves would fail the same way"
    return 1
  fi
  return 0
}

note "================================================================"
note "queue start: commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo ' (+UNCOMMITTED CHANGES)')"
note "split: datasets/$DATA/$SPLIT (seed-42 split, 82 primary / 117 secondary eligible test targets)"
note "waves: s42 s43 s44 (saprot_full, saprot_masked, esm2) then ligand_only s42"

run_wave 42 saprot_full saprot_masked esm2 || exit 1
run_wave 43 saprot_full saprot_masked esm2 || exit 1
run_wave 44 saprot_full saprot_masked esm2 || exit 1
run_wave 42 ligand_only || exit 1

note "queue finished: all waves done"
note "per-seed tables: result/wave_metrics_seed{42,43,44}.txt"
