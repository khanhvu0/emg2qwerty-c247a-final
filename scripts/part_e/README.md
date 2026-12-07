# Part E scripts

Run the commands from the repository root. See the [Part E archive](../../results/part_e/README.md) for evidence provenance and the main README for installation.

## Read and regenerate archived results

```sh
python scripts/part_e/verify_archived_experiment.py
python scripts/part_e/verify_heldout.py
python scripts/part_e/build_charts.py --output-dir /tmp/part-e-charts
```

The audit scripts read archived logs, CSVs and YAML files. They require PyYAML and do not load trained models. The chart command needs Matplotlib and writes a new `summary.csv` and four PNG/PDF figure pairs. The original figures are under `results/part_e/figures/`. Publication copies of the logs have documented redactions. Check original archive hashes against the source archives and publication hashes against the published files.

The optional workbook path requires a workspace Node runtime with the original `@oai/artifact-tool` package. Pass the root containing `node/bin/node` and `node/node_modules` as `--workbook-deps`. The read-back verifier requires openpyxl and Pillow.

```sh
python scripts/part_e/build_charts.py --output-dir /tmp/part-e-charts \
  --workbook-deps /path/to/workspace/dependencies
python scripts/part_e/build_charts_verify.py --output-dir /tmp/part-e-charts
```

`verify_fir.py` checks the archived filter design specifications via NumPy, SciPy and PyYAML. It prints the results and accepts an optional `--output /tmp/part-e-fir.csv`. `verify_heldout.py` also accepts `--output /tmp/part-e-heldout.csv` and an optional `--dataset-zip` for comparing the held-out recording's hash. `reference_count.py` reads the original full-session label count directly from the held-out HDF5 without model inference. Provide a resolved evaluation YAML and use `--dataset-dir` to replace the archived path.

## Reproduction launchers

These commands train models and evaluate checkpoints when invoked. Use a Linux GPU environment with the historical dependencies. The output directory must be new with an existing parent, and the dataset directory must directly contain the HDF5 files. The scripts use Python from the activated environment by default. An absolute executable path can be set with `PART_E_PYTHON`.

```sh
bash scripts/part_e/part-e-run-full.sh /absolute/path/to/hdf5 /absolute/path/to/new-training-dir

bash scripts/part_e/evaluate_on_vm.sh /absolute/path/to/hdf5 \
  /absolute/path/to/archived-training-run /absolute/path/to/new-evaluation-dir
```

Training runs the three rates consecutively with validation-only checkpoint selection. `part-e-epoch-metrics.py` is the original epoch CSV callback and launcher. The scripts expect the repository source on the Python path, which the Bash launchers set. Training writes `status.log` and `hz*.log` at the run root. Each rate directory contains `epoch-metrics.csv`, `hydra_configs/` and `checkpoints/`.

The held-out script requires the three original checkpoint binaries, original `hz*/hydra_configs/config.yaml` and sibling `hz*.log` files from the archived training run. Its hard-coded SHA-256 values identify those historical checkpoints. A fresh training replicate is a separate run and can produce different checkpoint hashes. The script checks each model's SHA-256 before and after evaluation, composes and checks the resolved configuration, and writes the per-rate evaluation log and exit status under the new evaluation directory.

## Script provenance

- `part-e-epoch-metrics.py` and `build_charts_workbook.mjs` match the recovered source bytes. The historical launcher sources and original chart instructions are preserved in `historical/` with private path placeholders where needed.
- The training launcher retains the experimental options, seed, order and callback. It accepts explicit dataset and output locations and runs on the current host. The original cloud runner's host lock, prerequisite marker, rolling symlink and automatic VM shutdown were specific to the historical environment.
- The evaluation launcher retains the original checkpoint checks, model configuration and validation/test procedure. It uses explicit locations and checks the same checkpoint suffix after a run is relocated. Its exit status is nonzero when an evaluation fails.
- The original chart renderer now reads the repository CSVs directly, includes a derived summary table and writes to a separate output directory. The archived workbook builder is still available as an optional mode. Its previous machine-specific runtime discovery and workbook formatter step were removed.
- Files in `historical/` describe the original archive layout and are reference material. The audit scripts now read the published layout, check archived evidence against the published result tables, and keep the published tables intact by default. Transfer-time checksums apply to the original archive bytes.
