# Part E — Sampling Rate and Acquisition Efficiency

We tested how much keystroke recognition accuracy a surface EMG system retained after reducing its effective sample rate. We digitally resampled 2,000 Hz wrist recordings, trained one BatchNorm TDSConv-CTC model from scratch at each reduced rate, and compared the selected models with the historical 2,000 Hz Part B BatchNorm reference.

## Data and configuration

Use subject `89335547` from the course Box archive `89335547.zip`, or obtain the same HDF5 sessions through the [upstream dataset setup](../README.md#setup). Extract the 18 recordings directly into one directory. The [official split](../config/user/single_user.yaml) specifies 16 training sessions, one validation session beginning `2021-06-04-1622862148-`, and one held-out session beginning `2021-06-02-1622682789-`. Keep the original session basenames. Training and validation used 8,000 native samples (4 s) per window, with up to 1,800 preceding and 200 following samples of context. Held-out evaluation consumed the full test session as one batch.

Enable [the experiment preset](../config/experiment/part_e.yaml) with `+experiment=part_e` and choose `part_e.rate=hz1000`, `hz500`, or `hz250`. For the native-rate reference, omit the preset.

| Rate (Hz) | Decimation factor | Raw samples removed | FFT / hop (samples) | Bins | MLP inputs per wrist | Trainable parameters |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 1 | 0% | 64 / 16 | 33 | 528 | 5,293,315 |
| 1,000 | 2 | 50% | 32 / 8 | 17 | 272 | 5,096,707 |
| 500 | 4 | 75% | 16 / 4 | 9 | 144 | 4,998,403 |
| 250 | 8 | 87.5% | 8 / 2 | 5 | 80 | 4,949,251 |

The [original transform](../emg2qwerty/transforms.py) applies an odd-length, symmetric Kaiser FIR before decimation. The passband edge is 80% of the target Nyquist frequency, the stopband starts at target Nyquist, and the cutoff is halfway between them. The order estimate uses a 1 dB margin over the 60 dB target. At 1,000, 500, and 250 Hz the filters use 75, 149, and 297 taps, respectively. The [archived response measurements](../results/part_e/fir_verification.csv) give worst stopband gains of −60.22, −60.70, and −60.95 dB.

Centered polyphase filtering aligns the FIR with retained samples, reflects the window boundaries, and truncates the result to `floor(input_length / decimation_factor)`. With the uncentered STFT, this preserves the native configuration’s frame count for the same input window. The STFT uses a 32 ms window, an 8 ms hop, a nominal 31.25 Hz bin spacing, and a 125 Hz frame rate at every rate. Window indices, timestamps, and CTC labels remain on the original timeline. Four width-32 TDSConv blocks shorten the feature sequence by 124 frames before CTC.

Training applies per-wrist channel rotation and up to ±60 ms alignment jitter on the native grid before filtering. It applies time and frequency masks after the STFT. A frequency-mask draw scales a width sampled on the 33-bin reference grid to the reduced bin count, then stochastically rounds the fractional width. This preserves the expected masked fraction of `1.5 / 33` per draw, about 4.5%. Time masking remains at up to three masks with width parameter 25 frames. Validation and test use the same deterministic transforms. Each wrist has 16 channels and projects to 384 features. The encoder and 99-class CTC output stay fixed.

## Training and held-out protocol

The reduced-rate runs used seed 1501, batch size 32, four data workers, Adam at an initial configured learning rate of `1e-3`, 10 epochs of linear warmup followed by cosine annealing, one NVIDIA L4 GPU, greedy CTC decoding, and 40 epochs. The checkpoint callback minimized `val/CER`. The Part E preset sets `evaluate_test: false`, so each training run selected its checkpoint and validated it without testing. In a separate archived pass, the evaluator loaded the selected checkpoint explicitly with `train=false evaluate_test=true`, checked its SHA-256 before and after evaluation, and logged validation and full-session test CER. Without the Part E preset, the [launcher](../emg2qwerty/train.py) retains its default validation-and-test behavior.

| Rate (Hz) | Min. validation CER | Held-out test CER | Selected epoch (one-based) | Checkpoint | Training wall time |
| ---: | ---: | ---: | ---: | --- | ---: |
| 2,000 (historical Part B) | 22.82% | 24.85% | 36 | `epoch=35-step=4320.ckpt` | Unavailable |
| 1,000 | 23.22% | 23.36% | 40 | `epoch=39-step=4800.ckpt` | 25:05 |
| 500 | 25.01% | 25.11% | 37 | `epoch=36-step=4440.ckpt` | 21:03 |
| 250 | 32.06% | 31.40% | 40 | `epoch=39-step=4800.ckpt` | 19:52 |

Checkpoint filenames use zero-based epoch indices. The epoch CSVs count completed epochs from one. In particular, the 500 Hz minimum occurred at epoch 37 and its epoch-40 validation CER was 25.28%. The three held-out CERs equal 1,081, 1,162, and 1,453 edits over 4,627 reference characters, respectively. CER is `(S + D + I) / N`. The inherited [metric](../emg2qwerty/metrics.py) calls `editops(prediction, reference)`, so its logged IER corresponds to standard deletions and its logged DER corresponds to standard insertions. The final test CSV preserves both conventions. Percentage-point deltas in the paper use the unrounded values.

Raw sample reduction describes the input grid. At 500 Hz, 75% fewer raw samples corresponded to 5.57% fewer trainable parameters relative to the 2,000 Hz architecture. The 4:02 wall-time saving from 1,000 to 500 Hz is 16.1% of the 1,000 Hz run. Wall time includes initialization and final validation, while feature cadence and encoder size are fixed.

## Reproduction

### Environment and inputs

The historical Linux runs used Ubuntu 22.04 on x86-64 with Python 3.10.12 and an NVIDIA L4. Key versions include Torch and TorchAudio 2.3.0, PyTorch Lightning 1.8.6, Hydra 1.3.2, OmegaConf 2.3.0, SciPy 1.13.1, and NumPy 1.26.4. See the [evidence index](../results/part_e/README.md) for dependency and GPU records. The Python version and native build tools matter for the KenLM extension imported by the decoder even in greedy mode.

From the repository root on compatible Linux, use the following setup.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

For frozen replay, obtain the original `Part-E-Results (2).zip` from the Part E contributor through the course or group handoff. The three immutable weights live under `Part-E-Results/batchnorm-1501.dFFtcP/hz{1000,500,250}/checkpoints/`. The 1,000 and 250 Hz checkpoints share a filename and have distinct SHA-256 hashes. Match checkpoints by rate and hash using [the final test records](../results/part_e/final_test_results.csv). The group repository includes the hashes, selected filenames, and run configurations. The raw subject data and Part E checkpoint binaries are external inputs. The separately trained Part B reference checkpoint and its full runtime environment were unavailable in the Part E archive.

### Rerun training from scratch

Run from the repository root after setting `PART_E_DATA` to the absolute recording directory. Use a fresh output directory for each rate. The recorder is the original epoch callback wrapper.

```bash
export PART_E_DATA=/absolute/path/to/subject-data
export OMP_NUM_THREADS=2

for rate in hz1000 hz500 hz250; do
  output="$PWD/logs/part_e/retrain/$rate"
  test ! -e "$output" || exit 1
  PYTHONPATH="$PWD:${PYTHONPATH:-}" python -u scripts/part_e/part-e-epoch-metrics.py \
    --config-path "$PWD/config" \
    user=single_user module.norm=batchnorm optimizer=adam decoder=ctc_greedy \
    seed=1501 batch_size=32 trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40 \
    +experiment=part_e "part_e.rate=$rate" train=true evaluate_test=false \
    "dataset.root='$PART_E_DATA'" "hydra.run.dir='$output'" || exit 1
done
```

Each directory receives `epoch-metrics.csv`, `hydra_configs/`, `checkpoints/`, and Lightning logs. The portable training launcher also records console output and timing for each rate.

```bash
mkdir -p logs/part_e
bash scripts/part_e/part-e-run-full.sh "$PART_E_DATA" "$PWD/logs/part_e/retrain_all"
```

Use either training route with a fresh output directory and no `checkpoints/` directory in the repository root. The [script index](../scripts/part_e/README.md) describes the original VM orchestration and the modifications to the launchers.

### Replay the frozen checkpoints

For all three rates, pass the original archive's run directory, which contains the original configs and console logs as well as the checkpoints. The replay wrapper compares the composed settings with the archived training settings, checks the checkpoint digest, and writes each evaluation to its own directory. On GNU/Linux, with the same data environment variable set as above:

```bash
export PART_E_ARCHIVED_RUN=/absolute/path/to/Part-E-Results/batchnorm-1501.dFFtcP
mkdir -p logs/part_e
bash scripts/part_e/evaluate_on_vm.sh \
  "$PART_E_DATA" "$PART_E_ARCHIVED_RUN" "$PWD/logs/part_e/frozen_replay"
```

The wrapper requires a new output directory. Each `hz*` subdirectory receives the command, resolved evaluation config, preflight, console output, exit status, and before/after checksums. For a single frozen checkpoint, the underlying invocation is:

```bash
export PART_E_RATE=hz500
export PART_E_CHECKPOINT="$PART_E_ARCHIVED_RUN/$PART_E_RATE/checkpoints/epoch=36-step=4440.ckpt"
export PART_E_OUT="$PWD/logs/part_e/frozen_hz500"
test ! -e "$PART_E_OUT" || exit 1
python -m emg2qwerty.train \
  user=single_user module.norm=batchnorm optimizer=adam decoder=ctc_greedy \
  seed=1501 batch_size=32 trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40 \
  +experiment=part_e "part_e.rate=$PART_E_RATE" train=false evaluate_test=true \
  "checkpoint='$PART_E_CHECKPOINT'" "dataset.root='$PART_E_DATA'" \
  "hydra.run.dir='$PART_E_OUT'"
```

Keep the single quotes inside the checkpoint override so Hydra can parse the equals signs in the filename. Select the rate-specific checkpoint listed above when changing rates.

## Manuscript evidence and regeneration

| Manuscript item | Repository evidence |
| --- | --- |
| Table 1 and the FIR design | [Part E preset](../config/experiment/part_e.yaml), [source transform](../emg2qwerty/transforms.py), [FIR response](../results/part_e/fir_verification.csv) |
| Table 4, reduced-rate validation, runtime and selected epochs | [Training-stage summary](../results/part_e/original_part_e_results.csv) and [training records](../results/part_e/training_logs/) |
| Table 4, final held-out CER and edit counts | [Final test results](../results/part_e/final_test_results.csv) and [frozen-run logs](../results/part_e/evaluation_logs/heldout-final-v2-r1/) |
| Table 4, historical reference | [Part B BatchNorm result](../results/part_e/historical_part_b_final.csv) |
| Figure 4 and Figure 5 | [Accuracy versus sample reduction](../results/part_e/figures/accuracy_vs_sample_reduction.png), [learning curves](../results/part_e/figures/), and three `epoch_metrics_hz*.csv` files |
| Discussion, architecture sizing | [Trainable parameter counts](../results/part_e/parameter_counts.csv) |
| Pre-training verification | [Source hashes, patch, and historical checks](../results/part_e/code_verification/) |

The training-stage summary preserves the original “Unevaluated” entries for the three reduced rates. The later frozen-evaluation records contain the completed held-out measurements. Regenerate the summary table and final figure panels directly from the published CSVs. The commands below require PyYAML for the audits and Matplotlib for the figures.

```bash
python scripts/part_e/verify_archived_experiment.py
python scripts/part_e/verify_heldout.py
python scripts/part_e/build_charts.py --output-dir /tmp/part-e-charts
```

The chart output contains `summary.csv` and four PNG/PDF figure pairs. The [script index](../scripts/part_e/README.md) documents the optional editable workbook and additional archive checks.

## Scope and limitations

Each reduced rate has one seed, one subject and one split. The historical Part B run was separate, with unverified exact environment parity. Lower rates jointly change available bandwidth and the first projection’s capacity. The minima at the last epoch for 1,000 and 250 Hz leave longer training untested. Centered filtering uses future samples. Digital resampling and training wall time leave physical acquisition accuracy, transmission and storage savings, inference latency, and power consumption unmeasured.

The archived Linux regression, real-recording alignment, training, and frozen inference are historical. Repository integration used source and config checks, archived data reconciliation, and synthetic regression checks. It did not execute training, frozen inference, real-recording evaluation, or cloud launch commands.
