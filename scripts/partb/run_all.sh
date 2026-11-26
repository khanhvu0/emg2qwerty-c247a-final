#!/usr/bin/env bash
# Every part (b) run (seed 1501), then the analysis. Run from the repo root.
# Skips a run whose log already holds final results, so it is safe to rerun.
set -uo pipefail
mkdir -p logs/partb
COMMON="user=single_user trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40 seed=1501 decoder=ctc_greedy"

run() {
  name=$1; shift
  if grep -q "'best_checkpoint'" "logs/partb/$name.log" 2>/dev/null; then
    echo "skip $name (done)"; return
  fi
  echo "START $name $(date -Is)" | tee -a logs/partb/status.txt
  python -m emg2qwerty.train $COMMON "$@" hydra.run.dir=logs/partb/$name > "logs/partb/$name.log" 2>&1
  echo "END $name exit=$? $(date -Is)" | tee -a logs/partb/status.txt
}

run batchnorm
run rtn module.norm=rtn
run acm specaug.freq_mask_mode=acm
run rtn_acm module.norm=rtn specaug.freq_mask_mode=acm
run rtn_acm_rsg module.norm=rtn specaug.freq_mask_mode=acm logspec.freq_bands=rsg6 module.in_features=96

python -m scripts.partb.collect_results
python -m scripts.partb.electrode_dropout
python -m scripts.partb.session_drift
python -m scripts.partb.make_figures
