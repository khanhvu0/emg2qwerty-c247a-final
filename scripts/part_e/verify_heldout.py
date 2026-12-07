"""Verify archived held-out logs and optionally export their derived audit CSV."""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re
import struct
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[2]
RATES = (2000, 1000, 500, 250)


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def checked_metric(log, key):
    values = re.findall(rf"'{re.escape(key)}': ([0-9.]+)", log)
    assert len(values) == 1, key
    return Decimal(values[0])


def fp32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def verify(evidence, dataset_zip, output_path):
    run = evidence / "evaluation_logs" / "heldout-final-v2-r1"
    reference = (run / "reference-count.log").read_text()
    ref_len = int(re.search(r"^reference_chars=(\d+)$", reference, re.M)[1])
    recording = Path(re.search(r"^recording=(.+)$", reference, re.M)[1])
    recording_sha = (run / "test-recording.sha256").read_text().split()[0]
    if dataset_zip is not None:
        with ZipFile(dataset_zip) as dataset:
            [name] = [path for path in dataset.namelist() if path.endswith("/" + recording.name)]
            with dataset.open(name) as session:
                digest = sha256()
                for chunk in iter(lambda: session.read(1024 * 1024), b""):
                    digest.update(chunk)
                assert digest.hexdigest() == recording_sha
        print("Held-out HDF5 SHA-256 matched the original subject archive.")

    archive_checksums = dict(
        (name, sha) for sha, name in
        (line.split() for line in (evidence / "training_logs/SHA256SUMS").read_text().splitlines())
    )
    summary = {int(row["sampling_rate_hz"]): row for row in
               read_rows(evidence / "original_part_e_results.csv")}
    [historical] = [row for row in read_rows(evidence / "historical_part_b_final.csv")
                    if row["run"] == "batchnorm" and row["split"] == "test"]
    baseline = Decimal(historical["CER"])

    def common(rate, test, status, **fields):
        train = summary[rate]
        return {
            "rate_hz": rate,
            "validation_cer_pct": train["best_val_cer_pct"],
            "test_cer_pct": test,
            "test_delta_vs_baseline_pp": test - baseline,
            "test_relative_change_vs_baseline_pct": (test - baseline) / baseline * 100,
            "status": status,
            "checkpoint": train["best_checkpoint"],
            "best_epoch_one_based": train["best_epoch"],
            **fields,
        }

    output = [common(2000, baseline, "Historical Part B", checkpoint_full_path=historical["best_checkpoint"],
                     provenance="historical_part_b_final.csv (BatchNorm test row)")]
    for rate in RATES[1:]:
        rate_name = f"hz{rate}"
        folder = run / rate_name
        log = (folder / "evaluation.log").read_text()
        assert (folder / "exit-status.txt").read_text().strip() == "0"
        config = yaml.safe_load((folder / "resolved-evaluation.yaml").read_text())
        assert config["train"] is False and config["evaluate_test"] is True
        assert config["decoder"]["_target_"].endswith(".CTCGreedyDecoder")
        assert config["module"]["norm"] == "batchnorm"
        assert config["transforms"]["test"] == config["transforms"]["val"]
        assert config["part_e"]["selected"]["sample_rate"] == rate
        assert config["dataset"]["test"][0]["session"] + ".hdf5" == recording.name
        checkpoint = config["checkpoint"]
        relative = summary[rate]["best_checkpoint"]
        assert checkpoint.endswith("/" + relative)
        sha, recorded = (folder / "checkpoint.sha256").read_text().split()
        assert recorded == checkpoint and sha == archive_checksums["./" + relative]
        for when in ("before", "after"):
            assert (folder / f"checkpoint-{when}.log").read_text().strip() == f"{checkpoint}: OK"
        assert f"Loading module from checkpoint {checkpoint}" in log
        assert "Testing DataLoader 0: 100%" in log and "1/1" in log
        assert "Epoch 0:" not in log and "Training DataLoader" not in log
        assert checked_metric(log, "val/CER") == Decimal(summary[rate]["best_val_cer_pct"])
        test = checked_metric(log, "test/CER")
        raw_ier = checked_metric(log, "test/IER")
        raw_der = checked_metric(log, "test/DER")
        ser = checked_metric(log, "test/SER")

        # editops(prediction, reference): logged insertions add missing characters,
        # logged deletions remove extra predictions. Use standard CER orientation.
        insertions, deletions, substitutions = (
            round(metric * ref_len / 100) for metric in (raw_der, raw_ier, ser)
        )
        errors = insertions + deletions + substitutions
        # Check every recovered integer against the exact logged float32 value.
        for count, metric in zip((insertions, deletions, substitutions, errors),
                                 (raw_der, raw_ier, ser, test)):
            assert fp32(count / ref_len * 100) == float(metric), (count, metric)
        output.append(common(
            rate, test, "Verified frozen held-out evaluation", checkpoint_full_path=checkpoint,
            checkpoint_sha256=sha, provenance=f"evaluation_logs/{run.name}/{rate_name}/evaluation.log",
            test_reference_chars=ref_len, test_predicted_chars=ref_len + insertions - deletions,
            insertions=insertions, deletions=deletions, substitutions=substitutions, total_edits=errors,
            standard_insertion_rate_pct=raw_der, standard_deletion_rate_pct=raw_ier,
            substitution_rate_pct=ser, logged_IER_pct=raw_ier, logged_DER_pct=raw_der,
            test_cer_exact_fraction_of_reference=f"{errors}/{ref_len}", test_recording_sha256=recording_sha,
        ))
        print(f"{rate}: CER={test}%, delta={test - baseline:+.12f} pp, "
              f"edits={errors}/{ref_len}, predicted={output[-1]['test_predicted_chars']}")

    recorded_path = evidence / "final_test_results.csv"
    recorded = read_rows(recorded_path)
    assert len(recorded) == len(output)
    path_field = "checkpoint_full_path"
    for recorded_row, derived in zip(recorded, output):
        for key, value in derived.items():
            if key == path_field:
                assert Path(recorded_row[key]).name == Path(value).name, key
            else:
                assert recorded_row[key] == str(value), (key, recorded_row[key], value)
    print("Derived evaluation metrics and identities agree with the published CSV.")
    if output_path is None:
        return
    if output_path.resolve() == recorded_path.resolve():
        raise ValueError("Choose an output path outside the archived test results CSV")
    header = list(dict.fromkeys(key for row in output for key in row))
    with output_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/part_e")
    parser.add_argument("--dataset-zip", type=Path, help="Optional original subject ZIP to verify by hash")
    parser.add_argument("--output", type=Path, help="Optional destination for the derived audit CSV")
    args = parser.parse_args()
    verify(args.results_dir, args.dataset_zip, args.output)
