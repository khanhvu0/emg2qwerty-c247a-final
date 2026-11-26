# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from emg2qwerty.modules import RollingTimeNorm, SpectrogramNorm

CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "config")


def brute_force_rtn(x: torch.Tensor, warmup: int, eps: float) -> torch.Tensor:
    x = x.double()
    T = x.shape[0]
    out = torch.empty_like(x)
    for t in range(T):
        seen = x[: max(t, min(warmup, T) - 1) + 1]
        mean = seen.mean(dim=0)
        var = seen.var(dim=0, unbiased=False)
        out[t] = (x[t] - mean) / torch.sqrt(var + eps)
    return out.float()


@pytest.mark.parametrize("T", [300, 50])
def test_matches_brute_force(T: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(T, 3, 2, 16, 33) * 2.0 - 3.0
    rtn = RollingTimeNorm(warmup=125, eps=0.1)
    assert torch.allclose(rtn(x), brute_force_rtn(x, 125, 0.1), atol=1e-5)


def test_causal_so_end_padding_does_not_leak() -> None:
    torch.manual_seed(0)
    x = torch.randn(400, 2, 2, 16, 33)
    padded = x.clone()
    padded[250:] = 0.0
    rtn = RollingTimeNorm(warmup=125)
    assert torch.equal(rtn(x)[:250], rtn(padded)[:250])


def test_removes_per_feature_offset() -> None:
    torch.manual_seed(0)
    x = torch.randn(300, 2, 2, 16, 33)
    offset = torch.randn(1, 2, 2, 16, 33) * 5.0
    rtn = RollingTimeNorm()
    assert torch.allclose(rtn(x), rtn(x + offset), atol=1e-4)


def test_long_session_stays_normalized() -> None:
    torch.manual_seed(0)
    x = torch.randn(150_000, 1, 2, 2, 4) * 0.5 - 4.0
    out = RollingTimeNorm(eps=1e-5)(x)
    tail = out[-10_000:]
    assert tail.mean().abs() < 0.05
    assert (tail.std() - 1.0).abs() < 0.05


def _build_module(*overrides: str):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        config = compose(config_name="base", overrides=list(overrides))
    return instantiate(
        config.module,
        optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler,
        decoder=config.decoder,
        _recursive_=False,
    )


@pytest.mark.parametrize(
    "overrides, norm_type",
    [([], SpectrogramNorm), (["module.norm=rtn"], RollingTimeNorm)],
)
def test_config_selects_norm(overrides: list[str], norm_type: type) -> None:
    module = _build_module(*overrides)
    assert isinstance(module.model[0], norm_type)

    module.eval()
    with torch.no_grad():
        emissions = module(torch.randn(300, 2, 2, 16, 33))
    assert emissions.shape[1:] == (2, 99)
    assert torch.isfinite(emissions).all()
