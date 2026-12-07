"""Read the original full-session reference length without any inference."""
import argparse
from pathlib import Path
import yaml
from emg2qwerty.data import EMGSessionData

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("resolved_config", type=Path)
parser.add_argument("--dataset-dir", type=Path, help="Override an archived dataset.root path")
args = parser.parse_args()
cfg = yaml.safe_load(args.resolved_config.read_text())
[entry] = cfg["dataset"]["test"]
base = args.dataset_dir or Path(cfg["dataset"]["root"])
recording = base / (entry["session"] + ".hdf5")
with EMGSessionData(recording) as session:
    first, last = session[0][session.TIMESTAMPS], session[-1][session.TIMESTAMPS]
    print("recording=" + str(recording))
    print(f"raw_samples={len(session)}")
    print(f"reference_chars={len(session.ground_truth(first, last))}")
