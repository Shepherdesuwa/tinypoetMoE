from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PARAMS = ROOT / "configs" / "params"


def load(name, path=None):
    file = Path(path) if path is not None else PARAMS / f"{name}.yaml"
    with file.open(encoding="utf-8") as stream:
        result = yaml.safe_load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"{file} must contain a YAML mapping")
    return result


def project_path(path):
    return ROOT / path
