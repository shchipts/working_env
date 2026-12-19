"""Load flat experiment settings over shared defaults."""

from pathlib import Path

import yaml


def load_config(profile: Path) -> dict:
    defaults = profile.with_name("default.yaml")
    return yaml.safe_load(defaults.read_text(encoding="utf-8")) | yaml.safe_load(
        profile.read_text(encoding="utf-8")
    )
