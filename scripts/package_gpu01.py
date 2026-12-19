"""Build the private Kaggle code dataset without local inputs or checkpoints."""

import argparse
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu50", action="store_true")
    gpu50 = parser.parse_args().gpu50
    name = "gpu50" if gpu50 else "gpu01"
    profile = "gpu_50_zones" if gpu50 else "cpu_debug"
    root = Path(__file__).resolve().parents[1]
    archive = root / f"outputs/kaggle/chartline_{name}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    sources = sorted((root / "src/chartline").rglob("*.py"))
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sources + [root / "configs/default.yaml", root / f"configs/{profile}.yaml"]:
            bundle.write(path, path.relative_to(root))
    print(archive)


if __name__ == "__main__":
    main()
