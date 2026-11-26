# C247A final project: emg2qwerty (sEMG to keystrokes)

UCLA ECE C147A/C247A Fall 2026 final project. The handout is `../final_project.pdf` and the group plan is `../c247a_project_plan.md`. Read both before planning work. This repo is a clone of the course fork https://github.com/Calvin-Pang/emg2qwerty (remote `upstream`). It is Hydra configs plus PyTorch Lightning 1.8.6.

Due Mon Dec 7, 2026, 11:59 PM PST. Group of 4. The write-up uses the NeurIPS 2024 template (`\usepackage[final]{neurips_2024}`), max 7 pages, excluding the contribution statement, AI usage statement and references. Code is submitted too, so graders must be able to rerun every reported number.

## Handout rules that bind every run

- Subject #89335547 only, with the official splits in `config/user/single_user.yaml` (16 train sessions, 1 val, 1 test).
- CTC loss. Metric is CER = (S + D + I) / N_chars.
- Part (a) is required. Compare at least one recurrent model (RNN/LSTM/GRU) against the TDS baseline. Our group also does (b) preprocessing/augmentation and (e) sampling rate.
- Choose models and hyperparameters on **val**. Report **test** once, at the end.
- Grading is Creativity 7, Insight 7, Performance 6, Write-up 4, capped at 20. Explaining *why* something worked counts as much as the CER.

## Group conventions (from the plan)

- Same epoch count for every run. The handout baseline is 40 epochs, but `config/base.yaml` defaults to 150, so always pass `trainer.max_epochs=40`.
- Same decoder for every run. Greedy (`decoder=ctc_greedy`) is the default.
- Same seed (`seed=1501`) unless running a second seed for mean ± spread.
- Every new method is a config option whose default reproduces the baseline. Never edit the baseline path in place.

## Pipeline (verified by reading the code)

- `emg2qwerty/transforms.py`. Raw EMG at 2 kHz goes through `ToTensor`, then (train only) `RandomBandRotation` per band with offsets {-1, 0, 1}, `TemporalAlignmentJitter` (max 120 samples = 60 ms), then `LogSpectrogram` (n_fft=64, hop=16, `center=False`, log10(power + 1e-6)), giving 33 freq bins at 125 frames/s. Last comes (train only) `SpecAugment` with up to 3 time masks of up to 25 frames and up to 2 freq masks of up to 4 bins, iid per channel.
- Model input is `(T, N, bands=2, electrodes=16, freq=33)`.
- `emg2qwerty/modules.py`. The model is a spectrogram norm (`SpectrogramNorm`, which is BatchNorm2d over 32 channels with stats over N, freq and T, or `RollingTimeNorm`), then `MultiBandRotationInvariantMLP` (one MLP per band, in_features 16×33=528, out 384, mean-pooled over rotations -1, 0, 1), then flatten to 768, then `TDSConvEncoder` (4 × [TDSConv2dBlock(24 ch, kernel 32) + FC block]), then Linear to 99 classes, then LogSoftmax.
- The TDS encoder has no padding. Each conv block trims 31 frames, so emissions are 124 frames shorter than inputs. `_step` subtracts this from `input_lengths`. A new encoder that keeps T must still produce correct `emission_lengths`.
- `emg2qwerty/lightning.py`, `WindowedEMGDataModule`, windows each split differently:
  - train: 8000-sample (4 s) windows with padding [1800, 200] (0.9 s past, 0.1 s future context), random jitter of the window offset. About 622 frames per window.
  - val: same windows and padding, no jitter.
  - test: **each whole session at once**, `batch_size=1`, no windowing or padding.
  - The first window of a session gets no left padding (`max(offset - left_padding, 0)`).
  - `collate` zero-pads at the **end** of the time axis.
- `config/`. `base.yaml` selects `user/single_user`, `transforms/log_spectrogram`, `model/tds_conv_ctc`, `optimizer/adam`, `lr_scheduler/linear_warmup_cosine_annealing`, `decoder/ctc_greedy` and `cluster/local`. The model file uses `@package _global_`, so its keys live under `module.*` and `datamodule.*`, not `model.*`.
- Data goes in `data/<session>.hdf5` (gitignored). Logs and checkpoints go to `logs/<date>/<time>/` (gitignored).

## Commands

Train the baseline, then the RTN variant:

```bash
python -m emg2qwerty.train user=single_user trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40
python -m emg2qwerty.train user=single_user trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40 module.norm=rtn
```

Evaluate a checkpoint (val + test):

```bash
python -m emg2qwerty.train user=single_user train=False checkpoint=/abs/path/to.ckpt trainer.accelerator=gpu decoder=ctc_greedy
```

Run the tests:

```bash
pytest -q emg2qwerty/tests
```

`emg2qwerty.decoder` imports `kenlm` at import time, so the whole `requirements.txt` must be installed, kenlm included, even for greedy decoding.

## Config options added for part (b)

- `module.norm=batchnorm|rtn`. The default `batchnorm` is the unchanged baseline. `rtn` swaps in `RollingTimeNorm`, a causal z-score per (sample, band, electrode, freq). Frame t uses the mean and variance of frames 0..t, frames before `module.rtn_warmup` (125) share the stats of the first 125 frames, and `module.rtn_eps` (0.1) is added to the variance. These match SplashNet (https://github.com/nhadidi/SplashNet). Stats are computed in float64 because test sequences are whole sessions.
- RTN stats reset at the start of every sequence the model sees. That is a 5 s window in train/val but a whole session in test. RTN is causal, so `collate`'s end-padding cannot change valid frames.
- `specaug.freq_mask_mode=specaug|acm`. `acm` replaces SpecAugment's frequency masks with Aggressive Channel Masking (`aggressive_channel_mask` in `transforms.py`). With probability `specaug.acm_prob` (2/3) a sample is masked, then every (band, electrode) gets k ~ U{0,1,2} masks of width U{0..2F-1} clamped to F over all time. SpecAugment's time masks stay on. SplashNet's own code instead draws k once per sample and drops time masks.
- `logspec.freq_bands=full|rsg6`. `rsg6` sums spectrogram power into SplashNet's 6 bands (31.25 to 1000 Hz, DC dropped), then takes the log. SplashNet's code sums log values instead. Pass `module.in_features=96` with it.

## Part (b) runs and analysis

- `scripts/partb/run_all.sh` reruns every part (b) run (seed 1501) and the analysis. It skips runs whose log already holds final results.
- Runs live in `logs/partb/<run>/` with logs in `logs/partb/<run>.log` (gitignored). Run names: `batchnorm`, `rtn`, `acm`, `rtn_acm`, `rtn_acm_rsg`. `batchnorm_s1502` and `rtn_s1502` are an earlier second-seed check.
- `python -m scripts.partb.<name>` from the repo root: `collect_results` (final metrics and per-epoch val CER from TensorBoard events), `electrode_dropout` (test CER with k electrodes zeroed in the log-spectrogram), `session_drift` (per-session offset from training statistics, raw vs RTN), `make_figures` (needs matplotlib). Outputs go to `results/partb/`, which is committed.
- `electrode_dropout` with k=0 must reproduce each run's logged test CER. Check that before trusting the other rows.

## Working rules

- Training runs on the group's GCloud GPU VM. Keep code changes small and config-driven so the VM checkout only needs `git pull`.
- Do not commit `data/`, `logs/`, checkpoints or `.env`.
- Every new module gets a behavior test in `emg2qwerty/tests/`. Run the full suite before pushing.
