"""Insight figure 1 data: how far each session's spectrogram statistics sit
from the training sessions', with BatchNorm-style global normalization
versus RTN.

BatchNorm at inference applies one fixed affine map learned on training data,
so it leaves each session's offset from the training statistics unchanged
(measured in training standard deviations). RTN normalizes every window by its
own running statistics, as in training (4 s windows plus 1 s of context).

For each session this reports the mean log-power and the RMS offset of its
per-feature mean from the training mean, in training-std units, for both
representations. Features are (band, electrode, freq bin).

Writes results/partb/session_drift.csv.
Usage: python -m scripts.partb.session_drift
"""

import csv

import torch

from emg2qwerty.data import EMGSessionData
from emg2qwerty.modules import RollingTimeNorm
from emg2qwerty.transforms import LogSpectrogram, ToTensor
from scripts.partb.common import REPO, RESULTS_DIR, run_config

WINDOW_FRAMES = 625  # 10000 samples (4 s window + 1 s padding) at hop 16


def session_features(path, logspec, rtn):
    with EMGSessionData(path) as session:
        emg = ToTensor()(session[:])
    spec = logspec(emg).double()  # (T, 2, 16, 33)
    windows = [w for w in spec.split(WINDOW_FRAMES) if len(w) == WINDOW_FRAMES]
    normed = torch.cat([rtn(w.unsqueeze(1)).squeeze(1) for w in windows])
    return spec.flatten(1), normed.flatten(1)


class Moments:
    def __init__(self):
        self.n, self.s, self.s2 = 0, 0.0, 0.0

    def add(self, x):
        self.n += len(x)
        self.s = self.s + x.sum(0)
        self.s2 = self.s2 + (x * x).sum(0)

    def mean(self):
        return self.s / self.n

    def std(self):
        return (self.s2 / self.n - self.mean() ** 2).clamp_min(1e-12).sqrt()


def main() -> None:
    config = run_config("batchnorm")
    logspec = LogSpectrogram()
    rtn = RollingTimeNorm(warmup=config.module.rtn_warmup, eps=config.module.rtn_eps)
    splits = {s: [d["session"] for d in config.dataset[s]] for s in ("train", "val", "test")}

    per_session = {}
    train = {"raw": Moments(), "rtn": Moments()}
    for split, sessions in splits.items():
        for session in sessions:
            raw, normed = session_features(REPO / "data" / f"{session}.hdf5", logspec, rtn)
            per_session[session] = (split, len(raw), raw.mean(0), normed.mean(0))
            if split == "train":
                train["raw"].add(raw)
                train["rtn"].add(normed)
            print(f"{split:5s} {session[:21]} frames={len(raw)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "session_drift.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "date", "split", "frames", "mean_logpower", "offset_batchnorm", "offset_rtn"])
        for session, (split, frames, mu_raw, mu_rtn) in per_session.items():
            off_raw = ((mu_raw - train["raw"].mean()) / train["raw"].std()).pow(2).mean().sqrt()
            off_rtn = ((mu_rtn - train["rtn"].mean()) / train["rtn"].std()).pow(2).mean().sqrt()
            w.writerow([session, session[:10], split, frames, float(mu_raw.mean()), float(off_raw), float(off_rtn)])
    print(f"wrote {RESULTS_DIR}/session_drift.csv")


if __name__ == "__main__":
    main()
