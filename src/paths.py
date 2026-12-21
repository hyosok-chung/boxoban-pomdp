"""Repository paths."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "models"
TRAIN_LEVELS = REPO / "data" / "boxoban-levels" / "unfiltered" / "train"
VALID_LEVELS = REPO / "data" / "boxoban-levels" / "unfiltered" / "valid"


def model_dir(name) -> Path:
    """A model folder: models/<name> (e.g. "ppo_map/5m"), or the given path if it exists."""
    path = Path(name)
    return path if path.is_dir() else MODELS / name
