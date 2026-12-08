# Submission verification

## Checks run on December 7, 2026

The integration was checked locally on macOS with Python 3.11, the prepared project dependencies, and CPU-only synthetic input. No model was trained or reevaluated. The verification used code, synthetic fixtures, and the archived research records.

| Check | Result |
| --- | --- |
| `python -m pytest -q -rs -p no:cacheprovider emg2qwerty/tests` | 66 tests and 39 subtests passed. One optional Part E test skipped with `PART_E_DATA_ROOT` unset. Three dependency deprecation warnings. |
| Python AST and `bash -n` | 42 Python files and four shell scripts parsed. |
| Hydra targets and experiment composition | All 19 unique targets under `config/` imported. Ten configurations composed and built with the official 16/1/1 split, transform lists, the correct temporal encoder, and matching spectral dimensions. CPU forward checks used synthetic tensors. |
| Seeded initialization and checkpoint interface | For TDSConv, GRU and CNN+GRU, seeded initial weights matched each original source revision tensor-for-tensor. Synthetic Lightning checkpoints made with the original constructors loaded into the integrated class with identical state. The CNN+GRU constructor retains Vishwanath’s original encoder-before-frontend initialization order. |
| Archived Part E evidence | `python scripts/part_e/verify_archived_experiment.py` and `python scripts/part_e/verify_heldout.py` passed. The held-out audit reconciled 1,081, 1,162, and 1,453 edits over 4,627 reference characters against the archived CSV. |
| Part A and B manuscript values | The archived Part A and B CERs and curve counts agree with the recorded model comparisons. For Part B, five 40-point curves, 50 electrode-dropout rows, and 18 session-drift records are present. Zero-dropout CER agrees with final test CER to within 0.000002 percentage points. The short-window and second-seed evidence gaps are documented in the part guides. |

The configured TDSConv, GRU, and CNN+GRU models have 5,293,315, 4,026,019, and 6,975,907 trainable parameters, respectively. The 1,000, 500, and 250 Hz presets have 5,096,707, 4,998,403, and 4,949,251 trainable parameters. These counts were checked by constructing the modules without weights or recordings.

## Historical records

- Part A PR #2 reported 64 tests passed and one course-data skip before Lincoln’s windowing tests were integrated. The original CNN+GRU run summary records 58 regression passes. See [Part A](part-a.md).
- [Part E’s archived verification directory](../results/part_e/code_verification/) contains previous Linux regression, real-recording alignment and smoke checks. The [training records](../results/part_e/training_logs/) and [frozen evaluation records](../results/part_e/evaluation_logs/) contain the historical experiment runs.
