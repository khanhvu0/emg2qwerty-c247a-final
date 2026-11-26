"""Collect final val/test metrics and per-epoch val CER for every part (b) run.

Writes results/partb/final.csv and results/partb/curves.csv.
Usage: python -m scripts.partb.collect_results
"""

import csv

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from scripts.partb.common import RESULTS_DIR, RUNS_DIR, final_metrics, finished_runs


def val_curve(run: str) -> list[float]:
    # The first event file is written by trainer.fit; later ones come from the
    # post-training validate/test calls and would add an extra point.
    events = sorted((RUNS_DIR / run / "lightning_logs" / "version_0").glob("events.out.tfevents.*"))
    acc = EventAccumulator(str(events[0]), size_guidance={"scalars": 0})
    acc.Reload()
    return [e.value for e in acc.Scalars("val/CER")]


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs = finished_runs()

    with open(RESULTS_DIR / "final.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "split", "CER", "SER", "IER", "DER", "best_checkpoint"])
        for run in runs:
            m = final_metrics(run)
            for split in ("val", "test"):
                s = m[f"{split}_metrics"][0]
                w.writerow([run, split] + [s[f"{split}/{k}"] for k in ("CER", "SER", "IER", "DER")] + [m["best_checkpoint"]])

    with open(RESULTS_DIR / "curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "epoch", "val_CER"])
        for run in runs:
            curve = val_curve(run)
            assert len(curve) == 40, f"{run}: {len(curve)} val points"
            w.writerows([run, epoch, cer] for epoch, cer in enumerate(curve))

    print(f"wrote {RESULTS_DIR}/final.csv and curves.csv for {runs}")


if __name__ == "__main__":
    main()
