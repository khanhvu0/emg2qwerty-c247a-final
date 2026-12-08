from pathlib import Path
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from emg2qwerty.charset import charset
from emg2qwerty.data import WindowedEMGDataset


def test_cnn_gru_sequence_lengths():
    config_dir = str(
        Path(__file__).resolve().parents[2] / "config"
    )

    with initialize_config_dir(
        config_dir=config_dir,
        version_base=None,
    ):
        config = compose(
            config_name="base",
            overrides=[
                "model=cnn_gru_ctc",
                "module.cnn_gru_hidden_size=32",
                "module.cnn_gru_channels=32",
            ],
        )

    model = instantiate(
        config.module,
        optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler,
        decoder=config.decoder,
        _recursive_=False,
    )

    labels = torch.tensor([1, 2], dtype=torch.int32)

    batch = WindowedEMGDataset.collate(
        [
            (torch.randn(length, 2, 16, 33), labels)
            for length in (12, 8)
        ]
    )

    with (
        patch.object(model, "log"),
        patch.object(
            model.ctc_loss,
            "forward",
            wraps=model.ctc_loss.forward,
        ) as ctc,
        patch.object(
            model.decoder,
            "decode_batch",
            wraps=model.decoder.decode_batch,
        ) as decoder,
    ):
        loss = model.training_step(batch)

    assert ctc.call_args.kwargs["log_probs"].shape == (
        8, 2, charset().num_classes
    )

    assert ctc.call_args.kwargs["input_lengths"].tolist() == [8, 4]
    assert decoder.call_args.kwargs["emission_lengths"].tolist() == [8, 4]

    assert torch.isfinite(loss)

    loss.backward()

    encoder = model.model[3]

    assert encoder.cnn[0].weight.grad is not None
    assert encoder.gru.weight_ih_l0.grad is not None
