"""Reconstruct the original Kaiser FIR design and measure its stopband."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import firwin, freqz, kaiserord
import yaml

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {1000: (75, -60.22), 500: (149, -60.70), 250: (297, -60.95)}


def verify(evidence, output_path):
    output = []
    for rate, expected in EXPECTED.items():
        path = evidence / f"training_logs/hz{rate}/resolved.yaml"
        spec = yaml.safe_load(path.read_text())["downsample"]
        raw_rate = spec["source_rate"]
        stop = spec["sample_rate"] / 2
        passband = spec["passband_fraction"] * stop
        # Same design and frequency grid as AntiAliasDownsample and its regression test.
        taps, beta = kaiserord(spec["attenuation_db"] + 1, (stop - passband) / (raw_rate / 2))
        kernel = firwin(taps | 1, (passband + stop) / 2, window=("kaiser", beta), fs=raw_rate)
        frequencies, response = freqz(kernel, worN=65536, fs=raw_rate)
        worst = 20 * np.log10(np.max(np.abs(response[frequencies >= stop])))
        assert (len(kernel), round(float(worst), 2)) == expected
        assert worst <= -spec["attenuation_db"]
        output.append((rate, len(kernel), passband, stop, worst))
        print(f"{rate} Hz: {len(kernel)} taps, passband {passband:g} Hz, "
              f"stopband {stop:g} Hz, worst gain {worst:.8f} dB")
    if output_path is None:
        return
    if output_path.resolve() == (evidence / "fir_verification.csv").resolve():
        raise ValueError("Choose an output path outside the archived FIR CSV")
    with output_path.open("w", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(("rate_hz", "fir_coefficients", "passband_edge_hz", "stopband_start_hz",
                         "worst_stopband_gain_db"))
        writer.writerows(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/part_e")
    parser.add_argument("--output", type=Path, help="Optional destination for the recomputed FIR CSV")
    args = parser.parse_args()
    verify(args.results_dir, args.output)
