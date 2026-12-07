import os
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.signal import freqz
from torch import nn

from emg2qwerty.modules import MultiBandRotationInvariantMLP, SpectrogramNorm, TDSConvEncoder
from emg2qwerty.transforms import AntiAliasDownsample, LogSpectrogram, SpecAugment


RATES = (1000, 500, 250)


class SamplingRateTest(unittest.TestCase):
    def test_filter_response_and_alignment(self) -> None:
        t = np.arange(8192) / 2000
        for rate in RATES:
            with self.subTest(rate=rate):
                downsample = AntiAliasDownsample(rate)
                f, h = freqz(downsample.kernel, worN=65536, fs=2000)
                self.assertLessEqual(abs(h[f >= rate / 2]).max(), 1e-3)
                np.testing.assert_allclose(abs(h[f <= 0.4 * rate]), 1, atol=0.002)

                # Without filtering, the upper tone would alias to 0.375 * rate.
                waveform = np.stack(
                    [np.cos(2 * np.pi * rate * t / 8), np.cos(2 * np.pi * rate * t * 0.625)],
                    axis=1,
                )
                filtered = downsample(torch.from_numpy(waveform)).numpy()
                interior = slice(64, -64)
                expected = waveform[::downsample.factor][interior, 0]
                np.testing.assert_allclose(filtered[interior, 0], expected, atol=0.002)
                self.assertLess(np.max(abs(filtered[interior, 1])), 1e-3)

                impulse = torch.zeros(8192)
                impulse[4096] = 1
                self.assertEqual(int(downsample(impulse).argmax()), 4096 // downsample.factor)
                constant = torch.ones(101, 2, 16)
                output = downsample(constant)
                self.assertEqual(output.shape, (len(constant) // downsample.factor, 2, 16))
                torch.testing.assert_close(output, torch.ones_like(output))

    def test_spectrogram_matches_frame_counts_at_window_boundaries(self) -> None:
        for rate in RATES:
            downsample = AntiAliasDownsample(rate)
            spec = LogSpectrogram(n_fft=rate // 125 * 4, hop_length=rate // 125, sample_rate=rate)
            for length in (7985, 7999, 8000, 8001, 8080, 8200, 9879, 9999, 10000):
                with self.subTest(rate=rate, length=length):
                    signal = torch.zeros(length, 2, 1)
                    features = spec(downsample(signal))
                    self.assertEqual(features.shape, (1 + (length - 64) // 16, 2, 1, spec.n_fft // 2 + 1))
                    self.assertTrue(torch.isfinite(features).all())

    def test_proportional_mask_expected_fraction_and_time_consistency(self) -> None:
        torch.manual_seed(1501)
        aug = SpecAugment(freq_mask_param=4, freq_mask_reference_bins=33)
        for bins in (17, 9, 5):
            with self.subTest(bins=bins):
                features = torch.ones(20000, bins, 3)  # channel, frequency, time
                masked = aug._proportional_frequency_mask(features) == 0
                self.assertTrue(torch.equal(masked.any(-1), masked.all(-1)))
                self.assertAlmostEqual(float(masked.float().mean()), 1.5 / 33, delta=0.003)
                self.assertTrue((masked[:, -1].any(-1)).any())

    def test_tds_ctc_forward_backward_from_resampled_windows(self) -> None:
        torch.manual_seed(1501)
        signal = torch.randn(8200, 2, 16)
        for rate in RATES:
            with self.subTest(rate=rate):
                hop = rate // 125
                spec = LogSpectrogram(n_fft=4 * hop, hop_length=hop, sample_rate=rate)
                features = spec(AntiAliasDownsample(rate)(signal))
                model = nn.Sequential(
                    SpectrogramNorm(channels=32),
                    MultiBandRotationInvariantMLP(
                        in_features=16 * features.shape[-1], mlp_features=[384], num_bands=2
                    ),
                    nn.Flatten(start_dim=2),
                    TDSConvEncoder(num_features=768, block_channels=[24] * 4, kernel_width=32),
                    nn.Linear(768, 99),
                    nn.LogSoftmax(dim=-1),
                )
                emissions = model(features.unsqueeze(1))
                self.assertEqual(len(emissions), len(features) - 124)
                loss = nn.CTCLoss()(
                    emissions, torch.tensor([[1, 2, 2, 3]]), [len(emissions)], [4]
                )
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))


class SamplingRateIntegrationTest(unittest.TestCase):
    def test_hydra_config_preserves_baseline_and_links_rate_settings(self) -> None:
        baseline = compose_config()
        self.assertEqual((baseline.logspec.n_fft, baseline.logspec.hop_length), (64, 16))
        self.assertEqual(baseline.module.in_features, 528)
        self.assertNotIn("freq_mask_reference_bins", baseline.specaug)
        self.assertNotIn("evaluate_test", baseline)
        for rate in RATES:
            with self.subTest(rate=rate):
                config = compose_config(rate)
                self.assertEqual(config.downsample.sample_rate, rate)
                self.assertEqual(config.logspec.sample_rate, rate)
                self.assertEqual(config.logspec.hop_length, rate // 125)
                self.assertEqual(config.logspec.n_fft, 4 * config.logspec.hop_length)
                self.assertEqual(config.module.in_features, 16 * (config.logspec.n_fft // 2 + 1))
                self.assertEqual(config.temporal_jitter.max_offset, 120)
                self.assertEqual(config.transforms.train[2], config.temporal_jitter)
                self.assertEqual(config.transforms.train[3], config.downsample)
                self.assertEqual(config.transforms.val, config.transforms.test)
                self.assertEqual(config.datamodule, baseline.datamodule)
                self.assertEqual(config.dataset.train, baseline.dataset.train)
                self.assertEqual(config.dataset.val, baseline.dataset.val)
                self.assertEqual(config.dataset.test, baseline.dataset.test)
                self.assertFalse(config.evaluate_test)

    @unittest.skipUnless(os.getenv("PART_E_DATA_ROOT"), "Set PART_E_DATA_ROOT to the course HDF5 directory")
    def test_course_data_label_alignment_and_cpu_ctc(self) -> None:
        from hydra.utils import instantiate

        from emg2qwerty.data import WindowedEMGDataset
        from emg2qwerty.transforms import Compose

        data_root = Path(os.environ["PART_E_DATA_ROOT"])
        baseline = compose_config()
        # Read validation labels only. Include the session's left edge, an interior
        # window, and its last complete target window to exercise clipped context.
        session = data_root / f"{baseline.dataset.val[0].session}.hdf5"

        def dataset(config):
            return WindowedEMGDataset(
                session,
                window_length=config.datamodule.window_length,
                padding=tuple(config.datamodule.padding),
                jitter=False,
                transform=Compose([instantiate(transform) for transform in config.transforms.val]),
            )

        reference = dataset(baseline)
        indices = (0, len(reference) // 2, len(reference) - 1)
        expected = [(len(features), labels) for features, labels in (reference[i] for i in indices)]
        for rate in RATES:
            with self.subTest(rate=rate):
                config = compose_config(rate)
                variant = dataset(config)
                self.assertEqual(len(variant), len(reference))
                samples = [variant[i] for i in indices]
                for (features, labels), (length, reference_labels) in zip(samples, expected):
                    self.assertEqual(len(features), length)
                    torch.testing.assert_close(labels, reference_labels)
                    self.assertTrue(torch.isfinite(features).all())

                model = instantiate(
                    config.module,
                    optimizer=config.optimizer,
                    lr_scheduler=config.lr_scheduler,
                    decoder=config.decoder,
                    _recursive_=False,
                )
                batch = WindowedEMGDataset.collate(samples)
                # Exercise the real CTC length calculation and greedy decoder.
                loss = model.training_step(batch, 0)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))


def compose_config(rate: int | None = None):
    from hydra import compose, initialize_config_dir

    overrides = ["trainer.max_epochs=40"]
    if rate is not None:
        overrides.extend(["+experiment=part_e", f"part_e.rate=hz{rate}"])
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[2] / "config"), version_base=None):
        return compose(config_name="base", overrides=overrides)
