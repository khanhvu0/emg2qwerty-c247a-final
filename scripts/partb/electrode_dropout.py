"""Insight figure 2 data: test CER when k electrodes are zeroed at test time.

For each run's best checkpoint, k of the 32 electrodes (both bands) are set to
0 in the log-spectrogram for the whole test session, the same value ACM masks
with. Each k > 0 is repeated over several random electrode draws, and every
model sees the same draws. No retraining.

Writes results/partb/electrode_dropout.csv.
Usage: python -m scripts.partb.electrode_dropout
"""

import csv

import numpy as np
import torch
from hydra.utils import instantiate

from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.lightning import TDSConvCTCModule
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.transforms import Compose
from scripts.partb.common import REPO, RESULTS_DIR, final_metrics, finished_runs, run_config

KS = [0, 2, 4, 8]
DRAWS = 3


def electrode_draws() -> dict[int, list[np.ndarray]]:
    rng = np.random.default_rng(0)
    return {k: [rng.choice(32, size=k, replace=False) for _ in range(DRAWS if k else 1)] for k in KS}


@torch.no_grad()
def test_cer(module, inputs, target, dropped: np.ndarray) -> dict[str, float]:
    x = inputs.clone()  # (T, 1, bands=2, C=16, freq)
    for e in dropped:
        x[:, :, e // 16, e % 16, :] = 0.0
    emissions = module(x.cuda())
    T_out = emissions.shape[0]
    prediction = module.decoder.decode_batch(
        emissions=emissions.cpu().numpy(), emission_lengths=np.array([T_out])
    )[0]
    metric = CharacterErrorRates()
    metric.update(prediction=prediction, target=target)
    return metric.compute()


def main() -> None:
    draws = electrode_draws()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "electrode_dropout.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "k", "draw", "electrodes", "CER", "SER", "IER", "DER"])
        for run in finished_runs():
            config = run_config(run)
            module = TDSConvCTCModule.load_from_checkpoint(
                final_metrics(run)["best_checkpoint"], decoder=config.decoder
            ).cuda().eval()
            dataset = WindowedEMGDataset(
                REPO / "data" / f"{config.dataset.test[0].session}.hdf5",
                transform=Compose([instantiate(c) for c in config.transforms.test]),
                window_length=None,
                padding=(0, 0),
                jitter=False,
            )
            inputs, targets = dataset[0]
            target = LabelData.from_labels(targets.numpy())
            for k, ks in draws.items():
                for i, dropped in enumerate(ks):
                    m = test_cer(module, inputs.unsqueeze(1), target, dropped)
                    w.writerow([run, k, i, " ".join(map(str, dropped)), m["CER"], m["SER"], m["IER"], m["DER"]])
                    print(f"{run:12s} k={k} draw={i} CER={m['CER']:.2f}", flush=True)
    print(f"wrote {RESULTS_DIR}/electrode_dropout.csv")


if __name__ == "__main__":
    main()
