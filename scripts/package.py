"""Build the shared Kaggle and Colab code archive, excluding data and weights."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    root = Path(__file__).resolve().parents[1]
    archive = root / "outputs/chartline.zip"
    archive.parent.mkdir(exist_ok=True)
    sources = (root / "src/chartline").rglob("*.py")
    configs = (root / "configs").glob("*")
    with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
        for path in sorted([*sources, *configs]):
            if path.suffix in {".yaml", ".py", ".rs"} and path.is_file():
                bundle.write(path, path.relative_to(root))
    print(archive)


if __name__ == "__main__":
    main()
