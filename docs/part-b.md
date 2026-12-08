# Part B · Representation and robustness

Khanh Vu added rolling time normalization (RTN) in `0470a04`, aggressive channel masking (ACM) and reduced spectral granularity (RSG) in `bcda652`, the analysis and training scripts in `8d2f3e2`, and the original results in `0601322`. RTN is in [`modules.py`](../emg2qwerty/modules.py), and ACM and RSG are in [`transforms.py`](../emg2qwerty/transforms.py). The [model](../config/model/tds_conv_ctc.yaml) and [spectrogram](../config/transforms/log_spectrogram.yaml) configs preserve the default reference, and [`run_all.sh`](../scripts/partb/run_all.sh) declares the original run overrides.

| Run | Hydra overrides on the shared TDSConv preset | Val CER | Test CER | Test CER, 8 zeroed | Best epoch, one-based |
| --- | --- | ---: | ---: | ---: | ---: |
| BatchNorm | Default | 22.82% | 24.85% | 34.24% | 36 |
| RTN | `module.norm=rtn` | 23.79% | 23.60% | 31.50% | 40 |
| ACM | `specaug.freq_mask_mode=acm` | 31.21% | 31.60% | 33.47% | 40 |
| RTN + ACM | Both | 28.13% | 26.45% | 27.86% | 39 |
| RTN + ACM + RSG | Both and `logspec.freq_bands=rsg6 module.in_features=96` | 30.59% | 28.44% | 29.59% | 40 |

## Manuscript evidence

- **Part B results table and §4.2** map to [`final.csv`](../results/partb/final.csv) and [`curves.csv`](../results/partb/curves.csv). There are 40 validation CER rows for each of the five seed-1501 runs. Checkpoint names and curve epochs are zero-based.
- **Figure 3 and the electrode-robustness comparison** map to [`electrode_dropout.csv`](../results/partb/electrode_dropout.csv) and [the original figure](../results/partb/fig_electrode_dropout.png). Each model sees the same three draws at each nonzero dropout count. The 8-zeroed column averages those draws. The zero-dropout CER matches the held-out CER in `final.csv`.
- **Session-drift analysis** maps to [`session_drift.csv`](../results/partb/session_drift.csv) and [the original figure](../results/partb/fig_session_drift.png). The held-out offset is 0.19253 training standard deviations before RTN and 0.00624 after. All recorded RTN offsets range from about 0.004 to 0.011.
- **Second seed** · The manuscript reports baseline validation/test CER of 22.86 ± 0.04% and 24.50 ± 0.36%, and RTN validation/test CER of 24.05 ± 0.25% and 23.71 ± 0.11%. The spread is half the range across seeds 1501 and 1502. The original [team notes](../CLAUDE.md) name `batchnorm_s1502` and `rtn_s1502`. The published Part B CSVs contain seed 1501 only. Khanh Vu needs to supply the seed-1502 final logs and corresponding Hydra snapshots, curves or TensorBoard runs, and checkpoint identifiers. The aggregate values above are transcribed from the manuscript without deriving individual seed scores.

## Reproduction

Set up the [environment and course split](../README.md#environment-and-external-inputs). The original script runs the five 40-epoch, seed-1501 jobs on one GPU and then runs the analyses. Run it in a separate checkout or copy so the scripts can write to `results/partb/` without overwriting this archive.

```bash
bash scripts/partb/run_all.sh
```

The scripts can also be run individually from the repository root. Use the original run names under `logs/partb/`, with each `<run>.log`, the run directory’s `hydra_configs/overrides.yaml`, TensorBoard events for curves, and the selected checkpoint. The electrode script reads the checkpoint path from the final metrics in each console log. If moving a historical run to another machine, update that path in a copy of the log to point to the unchanged checkpoint. Electrode analysis uses CUDA and the held-out recording. Drift analysis reads the 18 HDF5 sessions and the baseline run configuration.

```bash
python -m scripts.partb.collect_results
python -m scripts.partb.electrode_dropout
python -m scripts.partb.session_drift
python -m scripts.partb.make_figures
```

To repeat the second-seed comparison from scratch under the documented shared settings, rerun BatchNorm and RTN with seed 1502. These commands reconstruct the settings from the team notes and manuscript. Exact historical launch overrides remain unavailable.

```bash
mkdir -p logs/partb
for norm in batchnorm rtn; do
  run="${norm}_s1502"
  python -m emg2qwerty.train model=tds_conv_ctc user=single_user \
    "module.norm=$norm" decoder=ctc_greedy seed=1502 batch_size=32 \
    trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40 \
    "hydra.run.dir=logs/partb/$run" > "logs/partb/$run.log" 2>&1 || exit 1
done
```

The original `make_figures` script can render the committed CSVs independently of training, checkpoints, and data. The original synthetic tests are [`rtn_test.py`](../emg2qwerty/tests/rtn_test.py) and [`acm_rsg_test.py`](../emg2qwerty/tests/acm_rsg_test.py). The archived seed-1501 CSVs and figures are included. Original console logs, run-specific resolved Hydra snapshots and experiment checkpoints remain external.
