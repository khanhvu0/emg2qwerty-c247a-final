# Part A · Temporal architecture and inference

Lincoln Lam added [GRU](../config/model/gru_ctc.yaml) in `0dd8ad8`, archived the GRU and reference results at `1975cad`, and added the [short-window evaluator](../scripts/evaluate_windowing.py), [windowing tests](../emg2qwerty/tests/windowing_test.py), and CNN+GRU plotting support at `42662d8`. Vishwanath Durgam added [CNN+GRU](../config/model/cnn_gru_ctc.yaml) in `6769fff`, archived the results at `14633a9`, and integrated both models in [PR #2](https://github.com/khanhvu0/emg2qwerty-c247a-final/pull/2). Khanh Vu supplied the shared BatchNorm TDSConv reference.

The GRU encoder uses one unidirectional recurrent layer with 768 hidden units. CNN+GRU uses a valid stride-one 1D convolution with kernel size five and 768 channels, followed by ReLU and a GRU with the same recurrent width. The original configs select the encoder within the existing CTC module. The baseline uses the original TDSConv preset. All three preserve checkpoint state keys and use stride-one emissions. Relative to their input, TDSConv trims 124 frames, GRU trims zero, and CNN+GRU trims four.

## Manuscript evidence

| Architecture | Trainable parameters, rounded | Approx. wall time, manuscript | Validation CER | Test CER | Selected checkpoint |
| --- | ---: | ---: | ---: | ---: | --- |
| TDSConv | 5.29 M | ~21 min | 22.82% | 24.85% | `epoch=35-step=4320.ckpt` |
| GRU | 4.03 M | ~19 min | 45.50% | 91.42% | `epoch=36-step=4440.ckpt` |
| CNN+GRU | 6.98 M | ~29 min | 49.78% | 82.54% | `epoch=37-step=4560.ckpt` |

- **Figure 1** maps to the three model presets and the implementations in [`modules.py`](../emg2qwerty/modules.py) and [`lightning.py`](../emg2qwerty/lightning.py).
- **Figure 2 and the architecture comparison table** map to Lincoln’s [final CER](../results/parta/final.csv), [40-epoch validation curves](../results/parta/curves.csv), [comparison figures](../results/parta/), and Vishwanath’s [final CER](../results/parta/cnn_gru_final.csv), [40-epoch log](../results/parta/cnn_gru_curves.csv), and [run summary](../results/parta/cnn_gru_summary.json). The GRU and TDSConv curve CSV uses zero-based epoch indexes. The 35.20% and 83.98% values cited for epoch 20 are at index 20 in that CSV. The CNN+GRU CSV is one-based. Its best checkpoint is at epoch 38, index 37.
- **Parameter counts** are recorded for TDSConv in the [Part E comparison](../results/part_e/parameter_counts.csv) and for CNN+GRU in the original summary (6,975,907 total). The manuscript rounds GRU to 4.03 M. See the [submission verification record](submission-verification.md) for fresh configuration-based counts. The approximate wall times come from the manuscript and Part A PR documentation. The original timing logs and a separately archived GRU parameter summary were unavailable.
- **Full-session versus short-window GRU table** maps to the original evaluator and the manuscript transcription below. The original GRU final CSV corroborates the full-session CER and error rates. Raw short-window output and the character counts are available only as manuscript claims in the sources checked.

| GRU test metric | Full session | Four-second windows |
| --- | ---: | ---: |
| CER | 91.42% | 44.56% |
| Substitution | 0.02% | 18.41% |
| Deletion | 91.40% | 25.03% |
| Insertion | 0.00% | 1.12% |
| Predicted characters | 398 | 3,521 |
| Reference characters | 4,627 | 4,627 |

The short-window table is transcribed from the group manuscript, `ECE247A_Final_Research (11).docx`, §4.1. The evaluator's report uses reference-to-prediction insertion and deletion labels. The original `final.csv` preserves the inherited metric's prediction-to-reference labels, so its IER and DER map to standard deletion and insertion respectively.

## Reproduction

Follow the [environment and external inputs](../README.md#environment-and-external-inputs) from the repository root. These commands describe the shared settings. Use the original source revisions above when matching a contributor’s environment and run records.

```bash
for model in tds_conv_ctc gru_ctc cnn_gru_ctc; do
  python -m emg2qwerty.train "model=$model" user=single_user \
    module.norm=batchnorm decoder=ctc_greedy seed=1501 batch_size=32 \
    trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40 \
    "hydra.run.dir=logs/parta/$model" || exit 1
done
```

For the matched GRU inference diagnostic, use Lincoln’s original BatchNorm GRU checkpoint and the official held-out HDF5. The evaluator applies the original full-session STFT once, resets GRU state for each short window, discards overlapping emissions, and decodes the stitched stream once. An explicit output directory protects the archive.

```bash
python -m scripts.evaluate_windowing \
  --gru-checkpoint '/absolute/path/to/epoch=36-step=4440.ckpt' \
  --data-dir "$PWD/data" --output "$PWD/logs/parta/windowing" --device cpu
```

Lincoln’s [plotting script](../scripts/plot_gru_comparison.py) consumes the original GRU run directory, TensorBoard events, and console log. The source branch includes the resulting GRU/TDSConv figures and CSVs. Use the archived CNN+GRU inputs to add that series when the raw GRU log and event file are available:

```bash
python -m scripts.plot_gru_comparison /absolute/path/to/gru_run /absolute/path/to/gru.log \
  --cnn-gru-curves results/parta/cnn_gru_curves.csv \
  --cnn-gru-final results/parta/cnn_gru_final.csv --output logs/parta/plots
```

For lightweight verification, run the [GRU](../emg2qwerty/tests/gru_test.py), [CNN+GRU](../emg2qwerty/tests/cnn_gru_test.py), and [windowing](../emg2qwerty/tests/windowing_test.py) tests. Historical evidence includes the CNN+GRU summary’s 58 regression passes and PR #2’s 64 passes with one dataset-dependent test skipped.

## Files to recover from the contributors

- **Lincoln Lam** · Original `comparison.csv` and any console log or plot from the short-window run. GRU raw TensorBoard events, resolved run config, console timing and original selected checkpoint are external. The published curve and final CER CSVs and the original evaluator are included.
- **Vishwanath Durgam** · The resolved Hydra run snapshot, timing/console log, and original CNN+GRU checkpoint are external. The committed model config, detailed epoch CSV, final metrics, and JSON run summary are included.
- **Khanh Vu** · The original shared baseline checkpoint, exact training log and timing record are external. Its final metrics and full validation-CER curve are included.
