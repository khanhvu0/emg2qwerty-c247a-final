# Rebuild Part E charts

From the deliverables directory, run:

```sh
python3 source/build_charts.py
PYTHONDONTWRITEBYTECODE=1 python3 source/build_charts_verify.py
```

The builder reads the staged evidence and refreshes the workbook and all four PNG/PDF figure pairs at their existing paths. It uses Python 3.11+ with Matplotlib and the Codex workspace runtime's Node and Artifact Tool. Set `CODEX_CHART_DEPS` if the runtime dependencies are installed elsewhere. The read-back verifier also uses openpyxl and Pillow. Use `--figures-only` to build without Node.

To restage training evidence, pass `--archive '/local/path/Part-E-Results (2).zip'`. The builder extracts the summary and three epoch CSVs byte-for-byte, along with training logs, resolved configurations, and archive checksums. It streams checkpoint hashes from the archive. The archive provenance JSON records the verified identities.

## Optional evaluation inputs

| File under `evidence/` | Columns |
|---|---|
| `final_test_results.csv` | `rate_hz`, `test_cer_pct`, optional `status` and `checkpoint` |
| `parameter_counts.csv` | `rate_hz`, `trainable_parameters`, optional `status` and `approx_trainable_m` |
| `fir_verification.csv` | `rate_hz`, `fir_coefficients`, `worst_stopband_gain_db` |

`sampling_rate_hz` is also accepted. Use one row per rate and CER in percent units. A blank CER stays pending except for the archived historical 2,000 Hz result. A measured zero remains numeric. An optional checkpoint field is checked against the selected checkpoint filename. The evaluation logs and checkpoint hashes document the underlying run. Whole-number counts are shown in the exact column unless the status indicates a rounded, approximate, or unverified result. The rounded training-log and manuscript fallback values remain labeled.

The trade-off PNG/PDF and workbook chart incorporate supplied test values on rebuild. The Results worksheet subtracts the historical 2,000 Hz test CER from each rate's test CER in percentage points. The Runtime and Parameters worksheet reads FIR tap counts and signed stopband gains from the FIR CSV. If the trade-off figure has already been embedded in a manuscript, replace the embedded graphic or rebuild the manuscript after refresh.
