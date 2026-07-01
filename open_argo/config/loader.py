"""Load a :class:`RunConfig` from a YAML file (with validation)."""

from __future__ import annotations

from pathlib import Path

import yaml

from open_argo.config.schema import RunConfig


def load_config(path: str | Path) -> RunConfig:
    """Parse and validate a YAML experiment config into a :class:`RunConfig`."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return RunConfig.model_validate(raw)
