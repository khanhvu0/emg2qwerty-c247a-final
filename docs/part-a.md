# Part A: Temporal Architecture Comparison

## Experimental Setup

- Subject: 89335547
- Official training, validation and test splits
- Training epochs: 40
- Random seed: 1501
- Sampling rate: 2000 Hz
- BatchNorm spectrogram normalization
- Greedy CTC decoding
- Checkpoint selection based on validation CER

## Results

| Architecture | Parameters (M) | Runtime (min) | Val CER (%) | Test CER (%) |
|---|---:|---:|---:|---:|
| TDSConv | 5.29 | ~21 | 22.82 | 24.85 |
| GRU | 4.03 | ~19 | 45.50 | 91.42 |
| CNN+GRU | 6.98 | ~29 | 49.78 | 82.54 |

## Model Configurations

- GRU: config/model/gru_ctc.yaml
- CNN+GRU: config/model/cnn_gru_ctc.yaml

The GRU uses one unidirectional recurrent layer with 768 hidden units.

The CNN+GRU uses a Conv1d layer with 768 output channels, kernel size 5, stride 1 and no padding, followed by ReLU and a single GRU layer with 768 hidden units.

## Experimental Artifacts

- results/parta/curves.csv
- results/parta/final.csv
- results/parta/cnn_gru_curves.csv
- results/parta/cnn_gru_final.csv
- results/parta/cnn_gru_summary.json

The CNN+GRU best checkpoint was selected at epoch 38 (zero-based index 37).

## Reproducibility

Follow the environment and dataset setup in the repository README. Use the corresponding model configuration and shared experimental settings above.

The original CNN+GRU experiment is preserved at commit 14633a9. The integrated implementation changes the parameter initialization order, so use the original revision and archived training configuration when reproducing the reported experiment.

## Verification

Run the architecture-specific tests:

python -m pytest emg2qwerty/tests/gru_test.py emg2qwerty/tests/cnn_gru_test.py -v

Run the complete regression suite:

python -m pytest -q -rs

Local integration results: 64 passed, 1 skipped, 0 failed. The skipped Part E test requires access to the course dataset.

