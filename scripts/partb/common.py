import ast
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

REPO = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO / "logs" / "partb"
RESULTS_DIR = REPO / "results" / "partb"

# Part (b) runs, in report order. The baseline is our stand-in until Person 1's.
RUNS = ["batchnorm", "rtn", "acm", "rtn_acm", "rtn_acm_rsg"]


def finished_runs() -> list[str]:
    return [
        r for r in RUNS
        if (RUNS_DIR / f"{r}.log").exists() and "'best_checkpoint'" in (RUNS_DIR / f"{r}.log").read_text()
    ]


def run_overrides(run: str) -> list[str]:
    overrides = yaml.safe_load((RUNS_DIR / run / "hydra_configs" / "overrides.yaml").read_text())
    return [o for o in overrides if not o.startswith("hydra.")]


def run_config(run: str) -> DictConfig:
    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        return compose(config_name="base", overrides=run_overrides(run))


def final_metrics(run: str) -> dict:
    """The results dict ``train.py`` pprints after validating and testing the
    best checkpoint."""
    text = (RUNS_DIR / f"{run}.log").read_text().replace("\r", "\n")
    start = text.rindex("{'val_metrics'")
    end = text.index("}\n", text.index("'best_checkpoint'", start)) + 1
    return ast.literal_eval(text[start:end])
