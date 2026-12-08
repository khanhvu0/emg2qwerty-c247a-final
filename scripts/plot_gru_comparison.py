"""Create Part (a) tables and plots from a completed GRU run."""

import argparse
import ast
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


BASELINE_DIR = Path(__file__).resolve().parents[1] / "results" / "partb"
METRICS = ("CER", "SER", "IER", "DER")


def read_baseline(filename):
    with (BASELINE_DIR / filename).open(newline="") as file:
        return [row for row in csv.DictReader(file) if row["run"] == "batchnorm"]


def read_gru_metrics(log_path):
    text = log_path.read_text()
    start = text.rfind("{'val_metrics'")
    if start == -1:
        raise ValueError("The GRU log has no final evaluation results yet.")
    end = text.index("}\n", text.index("'best_checkpoint'", start)) + 1
    results = ast.literal_eval(text[start:end])
    rows = []
    for split in ("val", "test"):
        metrics = results[f"{split}_metrics"][0]
        rows.append(
            {
                "run": "gru",
                "split": split,
                **{key: metrics[f"{split}/{key}"] for key in METRICS},
                "best_checkpoint": Path(results["best_checkpoint"]).name,
            }
        )
    return rows


def read_gru_curve(run_dir):
    # The first event file belongs to fit(). Later files contain final evaluation.
    log_dir = run_dir / "lightning_logs" / "version_0"
    events = sorted(log_dir.glob("events.out.tfevents.*"))
    if not events:
        raise FileNotFoundError(f"No training TensorBoard event file in {run_dir}")
    history = EventAccumulator(str(events[0]), size_guidance={"scalars": 0}).Reload()
    curve = history.Scalars("val/CER")
    if len(curve) != 40:
        raise ValueError(f"Expected 40 validation points, found {len(curve)}.")
    return [
        {"run": "gru", "epoch": epoch, "val_CER": event.value}
        for epoch, event in enumerate(curve)
    ]


def read_cnn_gru_curve(path):
    with path.open(newline="") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: int(row["epoch"]))
    if [int(row["epoch"]) for row in rows] != list(range(1, 41)):
        raise ValueError("Expected CNN+GRU CSV epochs 1 through 40, once each.")
    # The exported CNN+GRU CSV starts at 1; the other curves start at 0.
    return [
        {"run": "cnn_gru", "epoch": int(row["epoch"]) - 1, "val_CER": row["val/CER"]}
        for row in rows
    ]


def read_cnn_gru_final(path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if sorted(row["split"] for row in rows) != ["test", "val"]:
        raise ValueError("Expected one CNN+GRU result for each of val and test.")
    return [
        {
            "run": "cnn_gru",
            "split": row["split"],
            **{key: row[key] for key in (*METRICS, "best_checkpoint")},
        }
        for row in rows
    ]


def write_csv(path, fields, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("console_log", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/parta"))
    parser.add_argument("--cnn-gru-curves", type=Path, help="Optional CNN+GRU epoch CSV.")
    parser.add_argument("--cnn-gru-final", type=Path, help="Optional CNN+GRU final metrics CSV.")
    args = parser.parse_args()

    final = read_baseline("final.csv") + read_gru_metrics(args.console_log)
    curves = read_baseline("curves.csv") + read_gru_curve(args.run_dir)
    if args.cnn_gru_curves is not None:
        curves += read_cnn_gru_curve(args.cnn_gru_curves)
    if args.cnn_gru_final is not None:
        final += read_cnn_gru_final(args.cnn_gru_final)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "final.csv", ["run", "split", *METRICS, "best_checkpoint"], final)
    write_csv(args.output / "curves.csv", ["run", "epoch", "val_CER"], curves)

    names = {"batchnorm": "TDS baseline", "gru": "GRU", "cnn_gru": "CNN+GRU"}
    colors = {"batchnorm": "tab:blue", "gru": "tab:orange", "cnn_gru": "tab:green"}
    fig, (full, late) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for run, name in names.items():
        rows = [row for row in curves if row["run"] == run]
        if not rows:
            continue
        epochs = [int(row["epoch"]) for row in rows]
        values = [float(row["val_CER"]) for row in rows]
        full.plot(epochs, values, label=name, color=colors[run])
        late.plot(epochs[10:], values[10:], label=name, color=colors[run])
    full.axvspan(0, 9.5, color="0.92", label="Warmup")
    full.set_title("All 40 epochs")
    late.set_title("After warmup")
    for ax in (full, late):
        ax.set(xlabel="Epoch", ylabel="Validation CER (%)")
        ax.legend()
    fig.savefig(args.output / "fig_val_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6), sharey=True, layout="constrained")
    for ax, split in zip(axes, ("val", "test")):
        rows = [row for row in final if row["split"] == split]
        bars = ax.bar(
            [names[row["run"]] for row in rows],
            [float(row["CER"]) for row in rows],
            color=[colors[row["run"]] for row in rows],
        )
        ax.bar_label(bars, fmt="%.2f%%", padding=3)
        ax.margins(y=0.15)
        ax.set_title("Validation" if split == "val" else "Test")
    axes[0].set_ylabel("CER (%)")
    fig.savefig(args.output / "fig_final_cer.png", dpi=180)
    plt.close(fig)
    print(f"Saved comparison CSVs and plots in {args.output}")


if __name__ == "__main__":
    main()
