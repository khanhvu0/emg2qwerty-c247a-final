# ECE247A final project

Fall 2026 · UCLA · George Babik, Vishwanath Durgam, Lincoln Lam, and Khanh Vu

This submission compares temporal architectures, input representations, and acquisition rates for surface-EMG keystroke recognition. All reported experiments use the official split for subject `89335547` (16 train, one validation, one held-out session). The shared reference is a 2,000 Hz BatchNorm TDSConv-CTC model. The main comparisons use 40 epochs, seed 1501, Adam with warmup and cosine annealing, greedy CTC decoding, and minimum validation CER for checkpoint selection.

## Code and evidence

| Direction | Source | Reproduction and manuscript evidence |
| --- | --- | --- |
| **A · Temporal architectures** | Lincoln Lam’s `gru` branch (`0dd8ad8`, `1975cad`, `42662d8`), Vishwanath Durgam’s `cnn-gru` branch (`6769fff`, `14633a9`), and Part A integration PR [#2](https://github.com/khanhvu0/emg2qwerty-c247a-final/pull/2) (`452a53f`) | [Part A guide](docs/part-a.md) and [original CER and learning curves](results/parta/). The guide includes the manuscript’s GRU windowing results and tracks the missing raw output. |
| **B · Representation and robustness** | Khanh Vu’s `0470a04` (RTN), `bcda652` (ACM and RSG), `8d2f3e2` (analysis and run scripts), and `0601322` (results) | [Part B guide](docs/part-b.md) and [original seed-1501 CSVs and figures](results/partb/). The guide identifies the missing seed-1502 outputs. |
| **E · Sampling rate and acquisition** | George Babik’s `part-e-sampling-rate` branch at `dc75b40`, integrated on `main` by `eb8e0d8`, `3faac54`, and `dba121c` | [Part E guide](docs/part-e.md) and [archive index](results/part_e/README.md). The archive includes the training records, final held-out evaluation, error counts, settings, verification logs, and figures. |

```text
config/             Hydra presets, data splits, and shared defaults
emg2qwerty/         Training, data, model, transforms, and tests
scripts/            Part A plotting and windowing, Part B analysis, Part E reproduction
results/
  parta/            Original GRU, CNN+GRU, and shared TDSConv results
  partb/            Original representation, drift, and dropout results
  part_e/           Original sampling-rate records and evaluation evidence
docs/               Reproduction guides and submission verification
```

## Environment and external inputs

Use Linux with Python 3.10 and a C++ toolchain for KenLM. The historical GPU experiments used an NVIDIA L4. From the extracted directory or checkout:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . matplotlib
python -m pytest -q -rs emg2qwerty/tests
```

Install the Python development headers and CMake before building KenLM. The decoder imports KenLM even when using greedy decoding. The command above runs the existing unit tests and skips the optional real-recording test by default. See the [submission verification record](docs/submission-verification.md) for the checks run for this branch. Historical test reports are cited in the relevant research guides.

Obtain the course-provided recording archive for subject `89335547` separately. Place its 18 HDF5 sessions directly in `data/` with the original basenames from [the split](config/user/single_user.yaml). To reproduce model scores from saved weights, use each contributor’s selected experiment checkpoint and its original settings. The guides list the exact known checkpoint names and evidence gaps. Train-from-scratch instructions use the same split and model configuration.

The submission ZIP omits `models/`, which contains upstream example checkpoint pointers and the large optional beam-search language model. Use the original upstream assets only for the upstream examples below. The research runs use greedy decoding. The ZIP also omits recordings, experimental weights, local environments, caches, and credentials. It includes the small ARPA fixture used by the decoder unit tests.

The source branch starts at `main` commit `dba121c` and includes the Part A PR history and Lincoln’s newer windowing commit. All Part B and E archived outputs were retained. The existing Part A PR and the separate KenLM CI PR [#1](https://github.com/khanhvu0/emg2qwerty-c247a-final/pull/1) provide historical context.

# Upstream emg2qwerty reference
[ [`Paper`](https://arxiv.org/abs/2410.20081) ] [ [`Dataset`](https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz) ] [ [`Blog`](https://ai.meta.com/blog/open-sourcing-surface-electromyography-datasets-neurips-2024/) ] [ [`BibTeX`](#citing-emg2qwerty) ]

A dataset of surface electromyography (sEMG) recordings while touch typing on a QWERTY keyboard with ground-truth, benchmarks and baselines.

<p align="center">
  <img src="https://github.com/user-attachments/assets/71a9f361-7685-4188-83c3-099a009b6b81" height="80%" width="80%" alt="alt="sEMG recording" >
</p>

## Setup

```shell
# Install [git-lfs](https://git-lfs.github.com/) (for pretrained checkpoints)
git lfs install

# Clone the repo, setup environment, and install local package
git clone git@github.com:joe-lin-tech/emg2qwerty.git ~/emg2qwerty 
cd ~/emg2qwerty
conda env create -f environment.yml
conda activate emg2qwerty
pip install -e .

# Download the dataset, extract, and symlink to ~/emg2qwerty/data
cd ~ && wget https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz
tar -xvzf emg2qwerty-data-2021-08.tar.gz
ln -s ~/emg2qwerty-data-2021-08 ~/emg2qwerty/data
```

## Data

The dataset consists of 1,136 files in total - 1,135 session files spanning 108 users and 346 hours of recording, and one `metadata.csv` file. Each session file is in a simple HDF5 format and includes the left and right sEMG signal data, prompted text, keylogger ground-truth, and their corresponding timestamps. `emg2qwerty.data.EMGSessionData` offers a programmatic read-only interface into the HDF5 session files.

To load the `metadata.csv` file and print dataset statistics,

```shell
python scripts/print_dataset_stats.py
```

<p align="center">
  <img src="https://user-images.githubusercontent.com/172884/131012947-66cab4c4-963c-4f1a-af12-47fea1681f09.png" alt="Dataset statistics" height="50%" width="50%">
</p>

To re-generate data splits,

```shell
python scripts/generate_splits.py
```

The following figure visualizes the dataset splits for training, validation and testing of generic and personalized user models. Refer to the paper for details of the benchmark setup and data splits.

<p align="center">
  <img src="https://user-images.githubusercontent.com/172884/131012465-504eccbf-8eac-4432-b8aa-0e453ad85b49.png" alt="Data splits">
</p>

To re-format data in [EEG BIDS format](https://bids-specification.readthedocs.io/en/stable/04-modality-specific-files/03-electroencephalography.html),

```shell
python scripts/convert_to_bids.py
```

## Training

Generic user model:

```shell
python -m emg2qwerty.train \
  user=generic \
  trainer.accelerator=gpu trainer.devices=8 \
  --multirun
```

Personalized user models:

```shell
python -m emg2qwerty.train \
  user="single_user" \
  trainer.accelerator=gpu trainer.devices=1
```

If you are using a Slurm cluster, include "cluster=slurm" override in the argument list of above commands to pick up `config/cluster/slurm.yaml`. This overrides the Hydra Launcher to use [Submitit plugin](https://hydra.cc/docs/plugins/submitit_launcher). Refer to Hydra documentation for the list of available launcher plugins if you are not using a Slurm cluster.

## Testing

Greedy decoding:

```shell
python -m emg2qwerty.train \
  user="glob(user*)" \
  checkpoint="${HOME}/emg2qwerty/models/personalized-finetuned/\${user}.ckpt" \
  train=False trainer.accelerator=cpu \
  decoder=ctc_greedy \
  hydra.launcher.mem_gb=64 \
  --multirun
```

Beam-search decoding with 6-gram character-level language model:

```shell
python -m emg2qwerty.train \
  user="glob(user*)" \
  checkpoint="${HOME}/emg2qwerty/models/personalized-finetuned/\${user}.ckpt" \
  train=False trainer.accelerator=cpu \
  decoder=ctc_beam \
  hydra.launcher.mem_gb=64 \
  --multirun
```

The 6-gram character-level language model, used by the first-pass beam-search decoder above, is generated from [WikiText-103 raw dataset](https://huggingface.co/datasets/wikitext), and built using [KenLM](https://github.com/kpu/kenlm). The LM is available under `models/lm/`, both in the binary format, and the human-readable [ARPA format](https://cmusphinx.github.io/wiki/arpaformat/). These can be regenerated as follows:

1. Build kenlm from source: <https://github.com/kpu/kenlm#compiling>
2. Run `./scripts/lm/build_char_lm.sh <ngram_order>`

## License

emg2qwerty is CC-BY-NC-4.0 licensed, as found in the LICENSE file.

## Citing emg2qwerty

```
@misc{sivakumar2024emg2qwertylargedatasetbaselines,
      title={emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography},
      author={Viswanath Sivakumar and Jeffrey Seely and Alan Du and Sean R Bittner and Adam Berenzweig and Anuoluwapo Bolarinwa and Alexandre Gramfort and Michael I Mandel},
      year={2024},
      eprint={2410.20081},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2410.20081},
}
```

## Part A: Temporal Architecture Comparison

See the [Part A reproduction guide](docs/part-a.md) for architecture configurations, experimental results and verification instructions.
