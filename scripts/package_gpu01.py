"""Build the private Kaggle code dataset without local inputs or checkpoints."""

import argparse
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu50", action="store_true")
    parser.add_argument("--gpufull", action="store_true")
    args = parser.parse_args()
    name = "gpufull" if args.gpufull else "gpu50" if args.gpu50 else "gpu01"
    profile = {"gpufull": "gpu_full", "gpu50": "gpu_50_zones", "gpu01": "cpu_debug"}[name]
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
