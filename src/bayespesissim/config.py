"""Local inputs and generated outputs. No file reads occur at import."""
import os
from pathlib import Path
import yaml
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def settings(name):
    with (ROOT / "config" / f"{name}.yaml").open(encoding="utf8") as stream:
        return yaml.safe_load(stream)


def data_root():
    return Path(settings("local")["data_root"]).expanduser().resolve()


OUTPUT = Path(os.environ.get("PESIS_OUTPUT", ROOT / "outputs"))
REPLAY = OUTPUT / "reconstruction"
FEATURES = OUTPUT / "match_sim"
MODEL = FEATURES / "value"
AUDIT = OUTPUT / "integrity"


def matches():
    """Keep local calendar days together to prevent same-day label leakage."""
    frame = pd.read_csv(REPLAY / "matches.csv", parse_dates=["day"])
    return (
        frame.loc[frame.year >= settings("model")["first_year"]]
        .sort_values(["day", "game_id"])
        .set_index("game_id", verify_integrity=True)
    )
