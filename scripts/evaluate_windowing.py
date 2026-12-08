"""Compare full-session and windowed GRU inference on the official test session."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.lightning import TDSConvCTCModule
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import GRUEncoder, SpectrogramNorm
from emg2qwerty.transforms import Compose


REPO = Path(__file__).resolve().parents[1]
METRICS = ("CER", "SER", "DER", "IER")
MODES = {"full_session": "Full session", "short_windows": "Short windows"}


def window_slices(raw_samples, frames, window, padding, n_fft, hop):
    """Yield input and output frame slices on the full session's STFT grid."""
    left, right = padding
    kept_until = 0
    for start in range(0, raw_samples, window):
        core_end = min(start + window, raw_samples)
        # Only use FFT frames that fit entirely inside the core + right context.
        stop = min(frames, (core_end + right - n_fft) // hop + 1)
        if stop <= kept_until:
            continue

        # Round context outward to the shared grid and discard already used frames.
        input_start = max(0, (start - left) // hop)
        yield slice(input_start, stop), slice(kept_until - input_start, None)
        kept_until = stop

    if kept_until != frames:
        raise ValueError("Windowed inference did not cover the full emission grid.")


def windowed_emissions(model, inputs, slices, device):
    chunks = []
    for input_slice, keep_slice in slices:
        # Each forward starts with a fresh GRU hidden state. The context is
        # visible to the model, but its overlapping emissions are discarded.
        emissions = model(inputs[input_slice].to(device))
        chunks.append(emissions[keep_slice].cpu())
    return torch.cat(chunks, dim=0)


def score(model, emissions, target):
    # Decode once, so CTC repeat/blank handling continues across window joins.
    prediction = model.decoder.decode_batch(emissions.numpy(), np.array([len(emissions)]))[0]
    metric = CharacterErrorRates()
    metric.update(prediction=prediction, target=target)
    original = metric.compute()
    # CharacterErrorRates edits prediction -> reference, so its IER counts
    # missing model characters and its DER counts extra model characters.
    return {
        "CER": original["CER"],
        "SER": original["SER"],
        "DER": original["IER"],
        "IER": original["DER"],
        "repo_DER": original["DER"],
        "repo_IER": original["IER"],
        "reference_chars": len(target),
        "predicted_chars": len(prediction),
        "emission_frames": len(emissions),
    }


@torch.inference_mode()
def compare(checkpoint, inputs, target, raw_samples, cfg, device):
    model = TDSConvCTCModule.load_from_checkpoint(
        checkpoint, map_location="cpu", decoder=cfg.decoder
    ).to(device).eval()
    if not isinstance(model.model[3], GRUEncoder):
        raise ValueError(f"{checkpoint} is not a GRU checkpoint.")
    if not isinstance(model.model[0], SpectrogramNorm):
        raise ValueError("Use the GRU checkpoint trained with BatchNorm.")

    print("GRU: evaluating the full session", flush=True)
    full = model(inputs.to(device)).cpu()
    slices = list(
        window_slices(
            raw_samples, len(inputs), cfg.datamodule.window_length,
            cfg.datamodule.padding, cfg.logspec.n_fft, cfg.logspec.hop_length,
        )
    )
    print(f"GRU: evaluating {len(slices)} windows", flush=True)
    windowed = windowed_emissions(model, inputs, slices, device)
    if full.shape != windowed.shape:
        raise ValueError(f"Emission shapes differ: {full.shape} vs {windowed.shape}")
    rows = []
    for mode, emissions in zip(MODES, (full, windowed)):
        rows.append(
            {
                "model": "GRU",
                "mode": mode,
                **score(model, emissions, target),
                "windows": 1 if mode == "full_session" else len(slices),
                "checkpoint": checkpoint.name,
            }
        )
    return rows


def save_results(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    titles = {
        "CER": "Character error rate",
        "SER": "Substitution rate",
        "DER": "Deletion rate",
        "IER": "Insertion rate",
    }
    fig, axes = plt.subplots(2, 2, figsize=(7, 5), layout="constrained")
    for axis, metric in zip(axes.flat, METRICS):
        labels = [MODES[row["mode"]] for row in rows]
        values = [row[metric] for row in rows]
        bars = axis.bar(labels, values, width=0.55, color=["tab:blue", "tab:orange"])
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        axis.set_title(titles[metric])
        axis.set_ylim(0, max(1, max(values)) * 1.27)
        axis.spines[["top", "right"]].set_visible(False)
    fig.supylabel("Percent of reference characters")
    fig.savefig(output / "comparison.png", dpi=300)
    fig.savefig(output / "comparison.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gru-checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=REPO / "data")
    parser.add_argument("--output", type=Path, default=REPO / "results/parta/windowing")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    if not args.gru_checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.gru_checkpoint}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)

    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg = compose(config_name="base", overrides=["user=single_user", "decoder=ctc_greedy"])
    session = cfg.dataset.test[0].session
    dataset = WindowedEMGDataset(
        args.data_dir / f"{session}.hdf5",
        transform=Compose([instantiate(transform) for transform in cfg.transforms.test]),
    )
    features, labels = dataset[0]  # The production test loader's whole-session path.
    inputs = features.unsqueeze(1)
    target = LabelData.from_labels(labels.numpy())
    rows = compare(
        args.gru_checkpoint, inputs, target, dataset.session_length, cfg, args.device
    )
    for row in rows:
        rates = ", ".join(f"{key} {row[key]:.2f}%" for key in METRICS)
        print(f"GRU {row['mode']}: {rates}", flush=True)
    save_results(rows, args.output)
    print(f"Saved comparison to {args.output}", flush=True)


if __name__ == "__main__":
    main()
