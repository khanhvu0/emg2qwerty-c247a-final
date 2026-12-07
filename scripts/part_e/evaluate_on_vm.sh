#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: $0 DATASET_DIR ARCHIVED_TRAINING_RUN_DIR NEW_EVALUATION_DIR" >&2
  exit 2
fi
script_dir="$(cd "$(dirname "$0")" && pwd)"
dataset="$(cd "$1" && pwd)"
run="$(cd "$2" && pwd)"
mkdir "$3"
out="$(cd "$3" && pwd)"
cd "$script_dir/../.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
python="${PART_E_PYTHON:-python}"
"$python" -V > "$out/runtime.txt"
"$python" -m pip freeze >> "$out/runtime.txt"
nvidia-smi >> "$out/runtime.txt"
cp "$script_dir/evaluate_on_vm.sh" "$out/launcher.sh"
sequence_status=0
for rate in 1000 500 250; do
  case "$rate" in
    1000) epoch=39; step=4800; features=272; cer=23.216659545898438; sha=62815daa91ed17e3e09ef48fd8c67d4f144a5c351571ea8961dffd6f5e5912ea ;;
    500) epoch=36; step=4440; features=144; cer=25.011075973510742; sha=3feaac91ece137c17fd4daf06478b14246c1ad533cd98c155b35a0582cf1b543 ;;
    250) epoch=39; step=4800; features=80; cer=32.05582809448242; sha=99d0d9fea9eea44efd2a04071f60698f9c3a33b5ad8c6911264c008463dfa209 ;;
  esac
  rate_dir="$out/hz$rate"
  mkdir "$rate_dir"
  ckpt="$run/hz$rate/checkpoints/epoch=$epoch-step=$step.ckpt"
  config="$run/hz$rate/hydra_configs/config.yaml"
  logfile="$run/hz$rate.log"
  printf '%s  %s\n' "$sha" "$ckpt" | sha256sum -c | tee "$rate_dir/checkpoint-before.log"
  sha256sum "$ckpt" > "$rate_dir/checkpoint.sha256"
  cp "$config" "$rate_dir/original-config.yaml"
  cp "$logfile" "$rate_dir/original-console.log"
  opts=(user=single_user module.norm=batchnorm optimizer=adam decoder=ctc_greedy seed=1501
        batch_size=32 trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40
        +experiment=part_e "part_e.rate=hz$rate" train=false evaluate_test=true
        "checkpoint='$ckpt'" "hydra.run.dir='$rate_dir/hydra_run'"
        "dataset.root='$dataset'" "trainer.default_root_dir='$rate_dir/hydra_run'"
        "callbacks=[{_target_:pytorch_lightning.callbacks.LearningRateMonitor},{_target_:pytorch_lightning.callbacks.ModelCheckpoint,dirpath:'$rate_dir/hydra_run/checkpoints',monitor:val/CER,mode:min,save_last:true,verbose:true}]")
  { printf 'cd %q\n' "$PWD"; printf '%q ' "$python" -m emg2qwerty.train "${opts[@]}"; printf '\n'; } > "$rate_dir/command.sh"
  "$python" -m emg2qwerty.train "${opts[@]}" --cfg job --resolve > "$rate_dir/resolved-evaluation.yaml" 2> "$rate_dir/composition.log"
  "$python" - "$config" "$rate_dir/resolved-evaluation.yaml" "$logfile" "$ckpt" "$rate" "$features" "$cer" <<'PY' | tee "$rate_dir/preflight.log"
import pathlib
import sys
import yaml
import re
from omegaconf import OmegaConf

old_path, new_path, log_path, ckpt, rate, features, cer = sys.argv[1:]
new = yaml.safe_load(pathlib.Path(new_path).read_text())
original = OmegaConf.load(old_path)
original.dataset.root = new["dataset"]["root"]
original.trainer.default_root_dir = new["trainer"]["default_root_dir"]
original.callbacks[1].dirpath = new["callbacks"][1]["dirpath"]
old = OmegaConf.to_container(original, resolve=True)
log = pathlib.Path(log_path).read_text()
assert new["train"] is False and new["evaluate_test"] is True and new["checkpoint"] == ckpt
assert new["module"]["norm"] == "batchnorm" and new["module"]["in_features"] == int(features)
assert new["decoder"]["_target_"].endswith(".CTCGreedyDecoder")
assert new["part_e"]["rate"] == f"hz{rate}"
assert [transform["_target_"].rsplit(".", 1)[-1] for transform in new["transforms"]["test"]] == [
    "ToTensor", "AntiAliasDownsample", "LogSpectrogram"]
assert new["transforms"]["test"] == new["transforms"]["val"]
assert new["transforms"]["test"][1]["sample_rate"] == int(rate)
assert new["transforms"]["test"][2]["n_fft"] * 1000 == 32 * int(rate)
assert new["transforms"]["test"][2]["hop_length"] * 1000 == 8 * int(rate)
for key in ("dataset", "transforms", "module", "decoder", "datamodule", "part_e", "seed", "batch_size"):
    assert new[key] == old[key], key
[test] = new["dataset"]["test"]
assert str(test["user"]) == "89335547" and test["session"].startswith("2021-06-02-1622682789-")
recording = pathlib.Path(new["dataset"]["root"], test["session"] + ".hdf5")
assert recording.is_file()
# The original launcher can have run in another directory.
selected = re.findall(r"'best_checkpoint': '([^']+)'", log)
assert pathlib.Path(selected[-1]).parts[-3:] == pathlib.Path(ckpt).parts[-3:]
assert float(re.findall(r"'val/CER': ([\d.]+)", log)[-1]) == float(cer)
print(f"checkpoint={ckpt}\narchived_validation_cer_pct={cer}\nheldout_recording={recording}\nin_features={features}")
PY
  echo "Starting held-out evaluation for hz$rate at $(date --iso-8601=seconds)" | tee -a "$out/status.log"
  set +e
  "$python" -m emg2qwerty.train "${opts[@]}" > "$rate_dir/evaluation.log" 2>&1
  result=$?
  set -e
  if (( result != 0 )); then
    sequence_status=$result
  fi
  echo "$result" > "$rate_dir/exit-status.txt"
  sha256sum -c "$rate_dir/checkpoint.sha256" | tee "$rate_dir/checkpoint-after.log"
  printf 'hz%s exit=%s %s\n' "$rate" "$result" "$(date --iso-8601=seconds)" | tee -a "$out/status.log"
  tail -13 "$rate_dir/evaluation.log"
done
exit "$sequence_status"
