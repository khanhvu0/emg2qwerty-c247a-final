"""Run the repository launcher with an additional per-epoch CSV callback."""
import csv
import math
from pathlib import Path
from time import perf_counter

from omegaconf import OmegaConf
from pytorch_lightning import Callback

from emg2qwerty import train, utils


class EpochMetrics(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        self.started = perf_counter()
        self.loss_sum = 0.0
        self.examples = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        examples = len(batch["input_lengths"])
        loss = float(outputs["loss"].detach())
        if not math.isfinite(loss):
            raise RuntimeError(f"Nonfinite training loss at batch {batch_idx}: {loss}")
        self.loss_sum += loss * examples
        self.examples += examples

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        values = (
            trainer.current_epoch + 1,
            self.loss_sum / self.examples,
            float(metrics["val/loss"]),
            float(metrics["val/CER"]),
            perf_counter() - self.started,
        )
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(f"Nonfinite epoch metrics: {values}")
        path = Path(trainer.default_root_dir) / "epoch-metrics.csv"
        write_header = not path.exists()
        with path.open("a", newline="") as output:
            writer = csv.writer(output)
            if write_header:
                writer.writerow(("epoch", "train_loss", "val_loss", "val_cer_pct", "epoch_seconds"))
            writer.writerow(values)


class RecordingTrainer(train.pl.Trainer):
    def __init__(self, *, callbacks, **kwargs):
        super().__init__(callbacks=[*callbacks, EpochMetrics()], **kwargs)


if __name__ == "__main__":
    train.pl.Trainer = RecordingTrainer
    OmegaConf.register_new_resolver("cpus_per_task", utils.cpus_per_task)
    train.main()
