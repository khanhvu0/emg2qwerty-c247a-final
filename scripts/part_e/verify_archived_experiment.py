"""Check experiment evidence through file inspection. No model imports or execution."""
import argparse
import ast
import csv
from datetime import datetime
import math
from pathlib import Path
import re
import string

import yaml

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {1000: (40, 4800, 1505), 500: (37, 4440, 1263), 250: (40, 4800, 1192)}


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def config(path):
    return yaml.safe_load(path.read_text())


def parameter_count(model):
    assert model["norm"] == "batchnorm" and model["mlp_features"] == [384]
    widths = model["mlp_features"]
    feature_dim = 2 * widths[-1]
    batch_norm = 2 * 32
    projection = 2 * (model["in_features"] + 1) * widths[0]
    temporal = sum(
        channels**2 * model["kernel_width"] + channels
        + 2 * feature_dim  # convolution layer norm
        + 2 * (feature_dim + 1) * feature_dim  # two affine layers
        + 2 * feature_dim  # fully connected layer norm
        for channels in model["block_channels"]
    )
    classes = len(string.ascii_letters + string.digits + string.punctuation) + 4 + 1
    ctc_head = (feature_dim + 1) * classes
    return batch_norm + projection + temporal + ctc_head


def verify(evidence, code):
    logs = evidence / "training_logs"
    for path in (code / "emg2qwerty").rglob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    for path in (code / "config").rglob("*.yaml"):
        config(path)
    print("Recovered Python AST and configuration YAML parses passed.")

    official_split = config(code / "config/user/single_user.yaml")["dataset"]
    assert [len(official_split[key]) for key in ("train", "val", "test")] == [16, 1, 1]
    sessions = [entry for group in official_split.values() for entry in group]
    assert {entry["user"] for entry in sessions} == {89335547}
    assert len({entry["session"] for entry in sessions}) == 18
    print("Dataset subject 89335547, disjoint 16/1/1 split.")
    print("Held-out session", official_split["test"][0]["session"])

    summary = {int(row["sampling_rate_hz"]): row
               for row in rows(evidence / "original_part_e_results.csv")}
    counts = {int(row["rate_hz"]): int(row["trainable_parameters"])
              for row in rows(evidence / "parameter_counts.csv")}
    result_status = {int(row["rate_hz"]): row for row in rows(evidence / "final_test_results.csv")}
    baseline = {row["split"]: row for row in rows(evidence / "historical_part_b_final.csv")
                if row["run"] == "batchnorm"}
    assert float(baseline["val"]["CER"]) == float(summary[2000]["best_val_cer_pct"])
    assert float(baseline["test"]["CER"]) == float(result_status[2000]["test_cer_pct"])
    assert parameter_count(config(code / "config/model/tds_conv_ctc.yaml")["module"]) == counts[2000]
    status = (logs / "status.log").read_text()

    for rate, (best_epoch, step, runtime) in EXPECTED.items():
        name = f"hz{rate}"
        frozen = config(logs / name / "resolved.yaml")
        assert frozen["dataset"] | {"root": None} == official_split | {"root": None}
        assert frozen["train"] is True and frozen["evaluate_test"] is False
        assert frozen["seed"] == 1501 and frozen["batch_size"] == 32
        assert frozen["trainer"]["max_epochs"] == 40
        assert frozen["optimizer"]["_target_"] == "torch.optim.Adam"
        assert frozen["optimizer"]["lr"] == 0.001
        assert frozen["lr_scheduler"]["scheduler"]["warmup_epochs"] == 10
        assert frozen["decoder"]["_target_"].endswith(".CTCGreedyDecoder")
        assert frozen["datamodule"]["window_length"] == 8000
        assert frozen["datamodule"]["padding"] == [1800, 200]
        transforms = frozen["transforms"]
        assert transforms["test"] == transforms["val"]
        assert [item["_target_"].rsplit(".", 1)[1] for item in transforms["train"]] == [
            "ToTensor", "ForEach", "TemporalAlignmentJitter", "AntiAliasDownsample",
            "LogSpectrogram", "SpecAugment"]
        assert transforms["train"][3:5] == transforms["val"][1:]
        assert transforms["train"][2]["max_offset"] == 120
        assert transforms["train"][5]["freq_mask_reference_bins"] == 33
        decimator, spectrum = transforms["val"][1:]
        assert decimator["source_rate"] == 2000 and decimator["sample_rate"] == rate
        assert decimator["passband_fraction"] == 0.8 and decimator["attenuation_db"] == 60
        assert spectrum["sample_rate"] == rate
        assert spectrum["n_fft"] * 1000 == 32 * rate and spectrum["hop_length"] * 1000 == 8 * rate
        assert frozen["module"]["in_features"] == 16 * (spectrum["n_fft"] // 2 + 1)

        records = rows(evidence / f"epoch_metrics_{name}.csv")
        assert [int(row["epoch"]) for row in records] == list(range(1, 41))
        assert all(math.isfinite(float(value)) for row in records for value in row.values())
        best = min(records, key=lambda row: float(row["val_cer_pct"]))
        selected_cer = float(best["val_cer_pct"])
        assert int(best["epoch"]) == int(summary[rate]["best_epoch"]) == best_epoch
        assert selected_cer == float(summary[rate]["best_val_cer_pct"])
        assert selected_cer - float(summary[2000]["best_val_cer_pct"]) == float(
            summary[rate]["delta_vs_baseline_pp"])

        matching = re.search(
            rf"Starting {name} at (\S+)\nFinished {name} at (\S+), runtime_seconds=(\d+)", status)
        start, end = map(datetime.fromisoformat, matching.group(1, 2))
        assert (end - start).total_seconds() == int(matching[3]) == runtime
        assert int(summary[rate]["runtime_seconds"]) == runtime

        launch_log = (logs / f"{name}.log").read_text()
        checkpoint = f"{name}/checkpoints/epoch={best_epoch - 1}-step={step}.ckpt"
        assert checkpoint == summary[rate]["best_checkpoint"] and checkpoint in launch_log
        assert "'test_metrics': []" in launch_log
        assert not summary[rate]["historical_test_cer_pct"]
        assert float(re.findall(r"'val/CER': ([\d.]+)", launch_log)[-1]) == selected_cer
        exact_count = parameter_count(frozen["module"])
        assert exact_count == counts[rate]
        mb = exact_count * 4 / 1e6
        assert f"{mb:.3f}    Total estimated model params size (MB)" in launch_log
        print(f"{name}: 40 epochs, E20={records[19]['val_cer_pct']}%, minimum={selected_cer}% "
              f"at epoch {best_epoch}, {runtime}s, {exact_count:,} trainable by architecture, "
              f"archived test metrics empty.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/part_e")
    parser.add_argument("--repo", type=Path, default=ROOT)
    args = parser.parse_args()
    verify(args.results_dir, args.repo)
