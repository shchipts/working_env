"""Load flat experiment settings over shared defaults."""

from pathlib import Path

import yaml


def load_config(profile: Path) -> dict:
    defaults = profile.with_name("default.yaml")
    return yaml.safe_load(defaults.read_text(encoding="utf-8")) | yaml.safe_load(
        profile.read_text(encoding="utf-8")
    )


def experiment(profile="cpu_debug", root=None, **changes):
    root = Path(root or Path.cwd()).resolve()
    if root.name == "notebooks":
        root = root.parent
    c = load_config(root / "configs" / f"{profile}.yaml")
    c.update(run=profile)
    c.update(changes)
    for k in ("data_dir", "output_dir"):
        c[k] = str(root / c[k])
    return c
