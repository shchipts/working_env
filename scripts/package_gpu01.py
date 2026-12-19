"""Build the private Kaggle code dataset without local inputs or checkpoints."""

import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    archive = root / "outputs/kaggle/chartline_gpu01.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    sources = sorted((root / "src/chartline").rglob("*.py"))
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sources + [root / "configs/default.yaml", root / "configs/cpu_debug.yaml"]:
            bundle.write(path, path.relative_to(root))
    print(archive)


if __name__ == "__main__":
    main()
