"""Configuration loader for simulation and defense parameters."""

from pathlib import Path
from typing import Any, Dict, Optional
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load YAML configuration from disk with safe defaults."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid configuration format in {path}")
    return data
