#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  echo "Usage: $0 DATASET_DIR NEW_RUN_DIR" >&2
  exit 2
fi
script_dir="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$script_dir/../.." && pwd)"
dataset="$(cd "$1" && pwd)"
mkdir "$2"
run_root="$(cd "$2" && pwd)"
cd "$repo"
test ! -e checkpoints
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
python="${PART_E_PYTHON:-python}"

finish() {
  result=$?
  trap - EXIT
  printf 'Sequence exit=%s at %s.\n' "$result" "$(date -Is)" >> "$run_root/status.log"
  exit "$result"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Run directory $run_root"
for rate in hz1000 hz500 hz250; do
  echo "Starting $rate at $(date -Is)" | tee -a "$run_root/status.log"
  start=$SECONDS
  "$python" -u "$script_dir/part-e-epoch-metrics.py" --config-path "$repo/config" \
    user=single_user module.norm=batchnorm optimizer=adam decoder=ctc_greedy \
    seed=1501 batch_size=32 trainer.accelerator=gpu trainer.devices=1 \
    trainer.max_epochs=40 +experiment=part_e "part_e.rate=$rate" \
    evaluate_test=false "dataset.root='$dataset'" "hydra.run.dir='$run_root/$rate'" \
    2>&1 | tee "$run_root/$rate.log"
  echo "Finished $rate at $(date -Is), runtime_seconds=$((SECONDS-start))" | tee -a "$run_root/status.log"
done
