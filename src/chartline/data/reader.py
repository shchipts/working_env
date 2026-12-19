import csv
import json
import random
from contextlib import contextmanager
from pathlib import Path

from PIL import Image


def rows(path):
    csv.field_size_limit(128 * 1024**2)
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def regions(c):
    root = Path(c["data_dir"])
    selected = {}
    for row in rows(root / c["selection"]):
        i, z = row["image_id"].strip(), int(row["zone_id"])
        if c.get("image_id") and i != c["image_id"]:
            continue
        if c.get("zone_id") is not None and z != c["zone_id"]:
            continue
        if z < 0:
            raise ValueError("Zone indices start at zero")
        selected.setdefault(i, set()).add(z)
    return read_regions(c, selected)


def read_regions(c, selected):
    """Read explicit image → zone sets independently of the training selection."""
    root = Path(c["data_dir"])
    scans = Scans(c)
    selected = selected.copy()
    result = {}
    for path in sorted(root.glob(c["annotations"])):
        for row in rows(path):
            i = row["id"]
            if i not in selected:
                continue
            boxes = json.loads(row["zone"])
            curves = json.loads(row["curves"])
            width, height = scans.size(i)
            for z in sorted(selected.pop(i)):
                box = tuple(map(int, boxes[z]))
                x, y, r, b = box
                # Preserve source coordinates. Only the crop bounds change.
                clipped = max(0, x), max(0, y), min(width, r), min(height, b)
                if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
                    raise ValueError(
                        f"{i} zone {z}: {box} has no usable area within {width}x{height}"
                    )
                result[i, z] = (clipped, curves)
    if selected or not result:
        raise ValueError(
            f"Check selection and annotation files. Missing IDs: {list(selected)}"
        )
    return result


def selection_plan(c):
    """Keep style labels as text and enforce an image-disjoint manual split."""
    plan, images = {}, {}
    for row in rows(Path(c["data_dir"]) / c["selection"]):
        i = row["image_id"].strip()
        z = int(row["zone_id"])
        part = (row.get("split") or "").strip()
        style = (row.get("visual_style") or "").strip()
        if not i or z < 0 or not style or part not in ("train", "val"):
            raise ValueError(f"Check image_id, zone_id, visual_style and split: {row}")
        if (i, z) in plan:
            raise ValueError(f"Duplicate selection: {i} zone {z}")
        if images.setdefault(i, part) != part:
            raise ValueError(f"Image {i} occurs in both train and val")
        plan[i, z] = part, style
    counts = {p: sum(v[0] == p for v in plan.values()) for p in ("train", "val")}
    expected = c.get("expected_zones")
    if not all(counts.values()) or (expected and counts != expected):
        raise ValueError(f"Selected zones {counts}, expected {expected or 'both splits'}")
    return plan


def split(c, regions, plan=None):
    keys = sorted(regions)
    if c.get("manual_split"):
        if plan is None:
            plan = selection_plan(c)
        if set(plan) != set(keys):
            raise ValueError("Selected zones differ from loaded regions")
        return ([k for k in keys if plan[k][0] == "train"],
                [k for k in keys if plan[k][0] == "val"])
    if c.get("single_window_debug"):
        if len(keys) != 1 or c.get("fixed_center") is None:
            raise ValueError("Single-window debug requires one zone and a fixed center")
        return keys, keys
    if c["device"] == "cpu":
        return keys, keys
    ids = sorted({i for i, z in keys})
    if len(ids) < 2:
        raise ValueError("Held-out validation needs at least two wells")
    rng = random.Random(c["seed"])
    rng.shuffle(ids)
    held = set(ids[: max(1, round(len(ids) * c["validation_fraction"]))])
    train = [k for k in keys if k[0] not in held]
    rng.shuffle(train)
    return train[: c.get("train_zone_limit")], [k for k in keys if k[0] in held]


class Scans:
    """Cache only the last opened image. Use only with trusted competition scans."""

    def __init__(self, c):
        self.root = Path(c["data_dir"])
        self.path = self.image = None
        self.paths = {}

    @contextmanager
    def _open(self, i, reference=False):
        name = i + (".png" if reference else ".tif")
        path = self.paths.get(name, self.root / name)
        if self.path is not None and self.path.name == name:
            path = self.path
        elif not path.exists():
            path = next(self.root.rglob(name), None)
            if path is None:
                raise FileNotFoundError(name)
            self.paths[name] = path
        # TIFF decoding can repeat Pillow's size check during the first crop.
        limit = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = 500_000_000
            if path != self.path:
                if self.image:
                    self.image.close()
                self.path = None
                self.image = Image.open(path)
                self.path = path
            yield self.image
        finally:
            Image.MAX_IMAGE_PIXELS = limit

    def size(self, i):
        """Read TIFF dimensions without decoding the scan."""
        with self._open(i) as image:
            try:
                return image.size
            finally:
                image.close()
                self.path = self.image = None

    def crop(self, i, box, reference=False):
        with self._open(i, reference) as image:
            if box[2] > image.width or box[3] > image.height:
                raise ValueError(f"{box} exceeds {self.path} dimensions {image.size}")
            tile = image.crop(box)
        if reference:
            return tile
        if "A" in tile.getbands():
            white = Image.new("RGB", tile.size, "white")
            white.paste(tile, mask=tile.getchannel("A"))
            return white
        return tile.convert("RGB")
