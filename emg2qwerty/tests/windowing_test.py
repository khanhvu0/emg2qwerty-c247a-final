from types import SimpleNamespace

import torch
from torch import nn

from emg2qwerty.data import LabelData
from emg2qwerty.decoder import CTCGreedyDecoder
from scripts.evaluate_windowing import score, window_slices, windowed_emissions


@torch.inference_mode()
def test_window_stitch_keeps_every_frame_once_including_partial_tail():
    raw_samples = 24_273
    n_fft, hop = 64, 16
    frames = (raw_samples - n_fft) // hop + 1
    features = torch.arange(frames).reshape(frames, 1, 1)
    slices = list(
        window_slices(raw_samples, frames, 8000, (1800, 200), n_fft, hop)
    )

    assert len(slices) == 4
    stitched = windowed_emissions(nn.Identity(), features, slices, "cpu")
    torch.testing.assert_close(stitched, features)


def test_report_uses_insertion_and_deletion_from_the_reference_perspective():
    decoder = CTCGreedyDecoder()
    model = SimpleNamespace(decoder=decoder)
    target = LabelData.from_str("ab")
    # A repeated frame label should decode to one 'a', leaving the 'b' missing.
    emissions = torch.zeros(2, 1, decoder._charset.num_classes)
    emissions[:, 0, target.labels[0]] = 1

    result = score(model, emissions, target)

    assert result["predicted_chars"] == 1
    assert result["CER"] == result["DER"] == result["repo_IER"] == 50
    assert result["IER"] == result["repo_DER"] == 0
