# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from emg2qwerty.transforms import (
    Compose,
    LogSpectrogram,
    SpecAugment,
    aggressive_channel_mask,
)

CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "config")


def test_acm_erase_rate_matches_plan() -> None:
    np.random.seed(0)
    F = 33
    mask = aggressive_channel_mask((20000, 2, 16, F))
    n_masked = mask.sum(axis=-1)
    full = (n_masked == F).mean()
    untouched = (n_masked == 0).mean()
    # k ~ U{0,1,2}; one mask erases w.p. 1/2, two masks w.p. >= 3/4.
    assert 0.41 < full < 0.46
    # k = 0 always, plus a width of 0 for every mask drawn.
    assert 1 / 3 < untouched < 1 / 3 + 0.03


def test_acm_masks_whole_time_axis_and_skips_specaug_freq_masks() -> None:
    np.random.seed(1)
    torch.manual_seed(1)
    x = torch.randn(200, 2, 16, 33)
    aug = SpecAugment(freq_mask_mode="acm", acm_prob=1.0, n_freq_masks=2, freq_mask_param=4)
    y = aug(x)
    zeroed = y == 0.0
    per_channel_bin = zeroed.all(dim=0)
    assert torch.equal(zeroed.any(dim=0), per_channel_bin)
    assert torch.equal(y[:, ~per_channel_bin], x[:, ~per_channel_bin])
    assert per_channel_bin.any()


def test_acm_prob_zero_is_identity() -> None:
    x = torch.randn(100, 2, 16, 33)
    aug = SpecAugment(freq_mask_mode="acm", acm_prob=0.0)
    assert torch.equal(aug(x), x)


def test_rsg_sums_power_into_six_bands_before_log() -> None:
    torch.manual_seed(0)
    emg = torch.randn(4000, 2, 16)
    full, rsg = LogSpectrogram(), LogSpectrogram(freq_bands="rsg6")
    power = 10 ** full(emg) - 1e-6  # (T, 2, 16, 33)
    out = rsg(emg)
    assert out.shape == (*power.shape[:-1], 6)
    groups = [(1, 2), (2, 4), (4, 8), (8, 12), (12, 22), (22, 33)]
    expected = torch.stack(
        [power[..., lo:hi].sum(-1) for lo, hi in groups], dim=-1
    )
    assert torch.allclose(out, torch.log10(expected + 1e-6), atol=1e-4)


@pytest.mark.parametrize(
    "overrides, freq",
    [
        (["specaug.freq_mask_mode=acm"], 33),
        (["module.norm=rtn", "specaug.freq_mask_mode=acm"], 33),
        (
            [
                "module.norm=rtn",
                "specaug.freq_mask_mode=acm",
                "logspec.freq_bands=rsg6",
                "module.in_features=96",
            ],
            6,
        ),
    ],
)
def test_planned_configs_run_end_to_end(overrides: list[str], freq: int) -> None:
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        config = compose(config_name="base", overrides=overrides)
    train_tf = Compose([instantiate(c) for c in config.transforms.train])
    val_tf = Compose([instantiate(c) for c in config.transforms.val])
    module = instantiate(
        config.module,
        optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler,
        decoder=config.decoder,
        _recursive_=False,
    )
    window = np.zeros(10000, dtype=[("emg_left", "f4", 16), ("emg_right", "f4", 16)])
    rng = np.random.default_rng(0)
    window["emg_left"] = rng.standard_normal((10000, 16))
    window["emg_right"] = rng.standard_normal((10000, 16))

    for tf in (train_tf, val_tf):
        x = tf(window)
        assert x.shape[1:] == (2, 16, freq)
        with torch.no_grad():
            module.eval()
            emissions = module(x.unsqueeze(1))
        assert emissions.shape[1:] == (1, 99)
        assert torch.isfinite(emissions).all()
