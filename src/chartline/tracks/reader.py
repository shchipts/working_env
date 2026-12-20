"""One trusted competition TIFF at a time, optionally inside an archive."""

import json
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile
from zipfile import ZipFile

import numpy as np
import yaml
from PIL import Image

from ..data.reader import rows


def settings(root, **overrides):
    root = Path(root).resolve()
    c = yaml.safe_load((root / "configs/track_detection.yaml").read_text()) | overrides
    c["data_dir"] = root / c["data_dir"]
    for name in ["annotations", "selection"]:
        c[name] = c["data_dir"] / c[name]
    archive = c["data_dir"] / "train_images_b02.zip"
    c["scans"] = Path(c["scans"] or (archive if archive.exists() else c["data_dir"]))
    c["output_dir"] = root / c["output_dir"] / c["mode"]
    if (
        not 0 < c["stride"] <= c["band_height"]
        or not 0 <= c["fallback_overlap"] < c["fallback_width"]
    ):
        raise ValueError("Check stride and fallback overlap")
    return c


def selected(c):
    if not c["selection"].exists() and c["mode"] != "selected":
        return {}
    return {
        (r["image_id"].strip(), int(r["zone_id"])): r.get("visual_style", "").strip()
        for r in rows(c["selection"])
    }


def records(c):
    mode = c["mode"]
    if mode == "debug":
        wanted = set(map(str, c["image_ids"]))
    elif mode == "selected":
        wanted = {i for i, z in selected(c)}
    elif mode == "full":
        wanted = None
    else:
        raise ValueError(mode)
    for r in rows(c["annotations"]):
        i = r["id"].strip()
        if wanted is not None:
            if i not in wanted:
                continue
            wanted.remove(i)
        yield i, r
        if wanted == set():
            break
    if wanted:
        raise ValueError(f"Missing annotation IDs: {sorted(wanted)}")


def index(path):
    """Prefer original scans over validation copies, then the shallowest path."""
    folder = path.is_dir()

    def priority(file):
        relative = file.relative_to(path)
        cached = any(part.casefold() == "validation_images" for part in relative.parts[:-1])
        return cached, len(relative.parts), relative.as_posix()

    if folder:
        names = (p for p in path.rglob("*") if p.is_file())
    else:
        with ZipFile(path) as z:
            names = z.namelist()
    result = {}
    for name in names:
        p = Path(name)
        if p.suffix.lower() not in (".tif", ".tiff") or p.name.startswith("._"):
            continue
        if p.stem in result:
            if not folder:
                raise ValueError(f"Duplicate TIFF in archive: {name}")
            if priority(p) >= priority(result[p.stem]):
                continue
        result[p.stem] = name
    return result


@contextmanager
def scan(c, files, i):
    from contextlib import ExitStack

    with ExitStack() as stack:
        src = files[i]
        if not c["scans"].is_dir():
            tmp = stack.enter_context(TemporaryFile())
            with ZipFile(c["scans"]) as z, z.open(src) as f:
                copyfileobj(f, tmp)
            tmp.seek(0)
            src = tmp
        old = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = 500_000_000
            with Image.open(src) as im:
                yield im
        finally:
            Image.MAX_IMAGE_PIXELS = old


def crop(im, y, b):
    band = im.crop((0, y, im.width, b))
    if "A" in band.getbands() or "transparency" in band.info:
        band = band.convert("RGBA")
        white = Image.new("RGB", band.size, "white")
        white.paste(band, mask=band.getchannel("A"))
        band = white
    return np.asarray(band.convert("RGB"))


def boxes(row, w, h):
    for z, (l, t, r, b) in enumerate(json.loads(row["zone"])):
        box = max(0, int(l)), max(0, int(t)), min(w, int(r)), min(h, int(b))
        if box[0] < box[2] and box[1] < box[3]:
            yield z, box
