"""Data side of the decoder width study: settings, archive reading, label maps,
the duplicate screen, the split and the training stream."""
from __future__ import annotations

import hashlib
import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pycocotools import mask as rle_tools
from torch.utils.data import Dataset, Sampler
from torchvision import tv_tensors
from torchvision.models import EfficientNet_B0_Weights
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF

CLASS_NAMES = ("background", "person", "car", "chair", "clock")
FOREGROUND = CLASS_NAMES[1:]
SPLIT_NAMES = ("train", "val", "test")
ARCHIVE_PATTERN = "RMDS_segmentation_dataset*.zip"
UNSEEN_PATTERN = "Gemini*.zip"
PICTURE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


@dataclass(frozen=True)
class StudyConfig:
    """Every setting of the study. The three arms differ only in the width listed in arm_widths."""

    side: int = 256                      # network input is side x side
    batch: int = 16
    epochs: int = 48
    steps_per_epoch: int = 64            # every arm gets epochs * steps_per_epoch updates
    lr_encoder: float = 2e-4             # pretrained layers move more slowly than the new decoder
    lr_decoder: float = 1e-3
    weight_decay: float = 1e-4
    poly_power: float = 0.9
    arm_widths: tuple = (("narrow", 16), ("medium", 40), ("wide", 96))
    seeds: tuple = (5, 55, 555)
    split_seed: int = 5150
    split_shares: tuple = (0.70, 0.15, 0.15)
    min_clock_images: int = 7            # lower bound on clock images in validation and in test
    hash_grid: int = 12                  # the duplicate signature uses a hash_grid x hash_grid tile grid
    hash_max_fraction: float = 0.05      # signatures closer than this share of bits count as copies
    focus_prob: float = 0.6              # chance that a training crop is centred on an object
    focus_area: tuple = (0.06, 0.45)     # crop area as a share of the image when centred on an object
    plain_area: tuple = (0.45, 1.0)      # crop area otherwise
    aspect_jitter: tuple = (0.75, 1.3333)
    colour_jitter: float = 0.2
    repeat_cap: int = 4                  # most times one image may enter the draw list
    bootstrap_reps: int = 2000
    bootstrap_seed: int = 515
    pilot_steps: int = 24                # timed updates per arm, long enough to drain the loader's prefetch queue
    loader_workers: int = 2
    budget_minutes: int = 150


def settings_digest(cfg: StudyConfig, *extra) -> str:
    """Short hash of the settings and anything else a saved run depends on (arm, seed, split)."""
    blob = json.dumps([asdict(cfg), list(extra)], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _extract(archive: Path, target: Path) -> Path:
    """Unpack a zip into target, leaving out the resource-fork entries some archivers add."""
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            leaf = Path(entry.filename).name
            if entry.is_dir() or entry.filename.startswith("__") or leaf.startswith("."):
                continue
            bundle.extract(entry, target)
    return target


def _search_roots(workdir: Path) -> list[Path]:
    """The working folder first, then the Colab upload area when it exists and is a different place."""
    colab = Path("/content")
    return [workdir] + ([colab] if colab.is_dir() and colab.resolve() != workdir.resolve() else [])


def _upload_or_fail(what: str) -> Path:
    """Ask for a file through the Colab upload dialog. Outside Colab there is nothing to ask, so fail."""
    try:
        from google.colab import files
    except ImportError as err:
        raise FileNotFoundError(f"{what} was not found in the working folder. Put it next to the notebook and run again.") from err
    print(f"{what} was not found, please choose it in the upload dialog.")
    received = files.upload()
    if not received:
        raise FileNotFoundError(f"No file was uploaded for {what}.")
    return Path(next(iter(received)))


def find_dataset(workdir: Path) -> Path:
    """Return the folder that holds annotations.json, unpacking or requesting the zip when needed."""
    roots = _search_roots(workdir)
    for root in roots:
        for hit in sorted(root.glob("annotations.json")) + sorted(root.glob("*/annotations.json")):
            if any(hit.parent.rglob("*.jpg")):
                return hit.parent
    archives = [z for root in roots for z in sorted(root.glob(ARCHIVE_PATTERN))]
    archive = archives[0] if archives else _upload_or_fail("The dataset zip")
    unpacked = _extract(archive, workdir / "dataset")
    hits = sorted(unpacked.rglob("annotations.json"))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one annotations.json inside {archive.name}, found {len(hits)}.")
    return hits[0].parent


def find_unseen_images(workdir: Path) -> list[Path]:
    """Return the generated test pictures, from a gemini folder, a zip, or an upload on Colab."""
    roots = _search_roots(workdir)
    for root in roots:
        pictures = sorted(p for p in (root / "gemini").glob("*") if p.suffix.lower() in PICTURE_SUFFIXES)
        if pictures:
            return pictures
    archives = [z for root in roots for z in sorted(root.glob(UNSEEN_PATTERN))]
    archive = archives[0] if archives else _upload_or_fail("The zip of generated test images")
    unpacked = _extract(archive, workdir / "gemini")
    pictures = sorted(p for p in unpacked.rglob("*") if p.suffix.lower() in PICTURE_SUFFIXES)
    if not pictures:
        raise FileNotFoundError(f"{archive.name} holds no pictures.")
    return pictures


def read_tables(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the annotation file into three tables: images, annotations and categories."""
    raw = json.loads((data_dir / "annotations.json").read_text(encoding="utf-8"))
    on_disk = {p.name: p for p in data_dir.rglob("*.jpg") if not p.name.startswith(".")}
    images = pd.DataFrame(raw["images"]).set_index("id").sort_index()
    missing = sorted(set(images["file_name"]) - set(on_disk))
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed images are not on disk, the first is {missing[0]}.")
    images["path"] = images["file_name"].map(on_disk)
    cats = pd.DataFrame(raw["categories"]).set_index("id")[["name"]]
    cats["label"] = [CLASS_NAMES.index(n) if n in FOREGROUND else 0 for n in cats["name"]]
    anns = pd.DataFrame(raw["annotations"])
    anns["label"] = anns["category_id"].map(cats["label"])
    anns["encoding"] = ["rle" if isinstance(s, dict) else "polygon" for s in anns["segmentation"]]
    return images, anns, cats


def _region(segmentation, height: int, width: int) -> np.ndarray:
    """Turn one annotation (polygon list, raw RLE or compressed RLE) into a boolean mask."""
    if isinstance(segmentation, dict):
        counts = segmentation["counts"]
        if isinstance(counts, list):
            packed = rle_tools.frPyObjects(segmentation, height, width)
        else:
            packed = {"size": segmentation["size"], "counts": counts.encode("ascii") if isinstance(counts, str) else counts}
        return rle_tools.decode(packed).astype(bool)
    rings = [ring for ring in segmentation if len(ring) >= 6]
    if not rings:
        return np.zeros((height, width), dtype=bool)
    return rle_tools.decode(rle_tools.merge(rle_tools.frPyObjects(rings, height, width))).astype(bool)


def build_label_maps(images: pd.DataFrame, anns: pd.DataFrame):
    """Rasterise every image into one label map and collect per-object and per-image statistics.

    Objects are painted from the largest to the smallest, so where two target classes overlap the
    smaller object stays visible. A small clock in front of a person would otherwise be erased.
    Returns the label maps, an object table, a per-image table and the number of contested pixels.
    """
    wanted = anns[anns["label"] > 0]
    by_image = {iid: grp for iid, grp in wanted.groupby("image_id")}
    label_maps, objects, rows, contested = {}, [], [], 0
    for iid, meta in images.iterrows():
        height, width = int(meta["height"]), int(meta["width"])
        canvas = np.zeros((height, width), dtype=np.uint8)
        regions = []
        if iid in by_image:
            for ann in by_image[iid].itertuples():
                region = _region(ann.segmentation, height, width)
                regions.append((int(region.sum()), int(ann.label), region, int(ann.iscrowd)))
        for area, label, region, crowd in sorted(regions, key=lambda r: -r[0]):
            contested += int((region & (canvas > 0) & (canvas != label)).sum())
            canvas[region] = label
            objects.append({"image_id": iid, "class": CLASS_NAMES[label], "area_px": area,
                            "area_share": area / (height * width), "crowd": crowd})
        counts = np.bincount(canvas.ravel(), minlength=len(CLASS_NAMES))
        rows.append({"image_id": iid, "pixels": height * width, **{f"px_{n}": int(c) for n, c in zip(CLASS_NAMES, counts)}})
        label_maps[iid] = canvas
    return label_maps, pd.DataFrame(objects), pd.DataFrame(rows).set_index("image_id"), contested


def tile_signature(picture: Image.Image, grid: int) -> np.ndarray:
    """Binary signature of a picture that survives resizing and recompression.

    The grey picture is averaged over a grid of tiles. One bit per tile says whether the tile is
    brighter than the median tile, and one bit per vertical neighbour pair says which of the two is
    brighter. The first part captures the layout, the second the local shading.
    """
    grey = np.asarray(picture.convert("L").resize((grid * 4, grid * 4), Image.BILINEAR), dtype=np.float32)
    tiles = grey.reshape(grid, 4, grid, 4).mean(axis=(1, 3))
    return np.concatenate([(tiles > np.median(tiles)).ravel(), (tiles[1:] > tiles[:-1]).ravel()])


def signature_distances(images: pd.DataFrame, cfg: StudyConfig) -> tuple[np.ndarray, int]:
    """Number of differing signature bits between every pair of pictures, with the bit count."""
    bits = np.stack([tile_signature(Image.open(p), cfg.hash_grid) for p in images["path"]])
    return (bits[:, None, :] != bits[None, :, :]).sum(axis=2), bits.shape[1]


def rank_pairs(images: pd.DataFrame, distance: np.ndarray) -> pd.DataFrame:
    """All picture pairs, closest first."""
    ids = np.asarray(images.index)
    first, second = np.triu_indices(len(ids), k=1)
    table = pd.DataFrame({"image_a": ids[first], "image_b": ids[second], "differing_bits": distance[first, second]})
    return table.sort_values("differing_bits", kind="stable").reset_index(drop=True)


def copy_groups(flagged: pd.DataFrame) -> list[list[int]]:
    """Merge flagged pairs into groups, so that a chain of copies ends up in one group."""
    owner = {}
    for a, b in zip(flagged["image_a"], flagged["image_b"]):
        merged = owner.get(a, {a}) | owner.get(b, {b})
        for member in merged:
            owner[member] = merged
    return [list(group) for group in sorted({tuple(sorted(int(i) for i in g)) for g in owner.values()})]


def split_images(per_image: pd.DataFrame, groups: list[list[int]], cfg: StudyConfig) -> dict[str, list[int]]:
    """Split by image into train, validation and test.

    Groups of near copies go to training as a whole, so no copy can sit on both sides of a boundary.
    Clock images are placed next, largest clock first, each into the split that is furthest below its
    share of clock pixels, with a fixed number of clock images per split. The remaining images are
    shuffled inside each person, car and chair presence pattern and dealt out to the exact sizes.
    """
    shares = dict(zip(SPLIT_NAMES, cfg.split_shares))
    total = len(per_image)
    size = {name: round(total * shares[name]) for name in ("val", "test")}
    size["train"] = total - size["val"] - size["test"]
    home = {iid: "train" for group in groups for iid in group}

    clock = per_image["px_clock"]
    clock_ids = [iid for iid in clock[clock > 0].sort_values(ascending=False, kind="stable").index if iid not in home]
    quota = {name: max(cfg.min_clock_images, round(int((clock > 0).sum()) * shares[name])) for name in ("val", "test")}
    quota["train"] = len(clock_ids) - quota["val"] - quota["test"]
    if quota["train"] < 0:
        raise ValueError("Too few clock images to give validation and test their minimum.")
    mass = {name: 0 for name in SPLIT_NAMES}
    mass["train"] = int(clock[[iid for iid in home if clock[iid] > 0]].sum())
    placed = dict.fromkeys(SPLIT_NAMES, 0)
    for iid in clock_ids:
        open_splits = [name for name in SPLIT_NAMES if placed[name] < quota[name]]
        pick = min(open_splits, key=lambda name: mass[name] / shares[name])
        home[iid], mass[pick], placed[pick] = pick, mass[pick] + int(clock[iid]), placed[pick] + 1

    rng = np.random.default_rng(cfg.split_seed)
    rest = per_image.loc[[iid for iid in per_image.index if iid not in home]]
    pattern = sum((rest[f"px_{name}"] > 0).astype(int) * weight for name, weight in zip(("person", "car", "chair"), (4, 2, 1)))
    order = rest.assign(pattern=pattern, shuffle=rng.random(len(rest))).sort_values(["pattern", "shuffle"]).index
    room = {name: size[name] - sum(1 for v in home.values() if v == name) for name in SPLIT_NAMES}
    given = dict.fromkeys(SPLIT_NAMES, 0)
    for position, iid in enumerate(order, start=1):
        open_splits = [name for name in SPLIT_NAMES if given[name] < room[name]]
        pick = max(open_splits, key=lambda name: room[name] / len(order) * position - given[name])
        home[iid], given[pick] = pick, given[pick] + 1
    return {name: sorted(int(iid) for iid, where in home.items() if where == name) for name in SPLIT_NAMES}


class ObjectZoom(torch.nn.Module):
    """Random crop that, part of the time, is placed on the smallest target class in the image.

    Squeezing a whole photograph into the input square shrinks small objects to a few pixels. A crop
    that starts from an object pixel and covers a small share of the image shows that object enlarged.
    The class with the fewest pixels in the image is used, because that is the one a plain crop would
    show least. The remaining crops are placed freely and keep objects near their natural size.
    """

    def __init__(self, cfg: StudyConfig):
        super().__init__()
        self.cfg = cfg

    def forward(self, picture, labels):
        cfg = self.cfg
        height, width = labels.shape[-2:]
        pixels = torch.bincount(labels.reshape(-1), minlength=len(CLASS_NAMES))[1:]
        focus = bool(pixels.sum() > 0) and torch.rand(()).item() < cfg.focus_prob
        low, high = cfg.focus_area if focus else cfg.plain_area
        area = low + (high - low) * torch.rand(()).item()
        ratio = math.exp(torch.empty(()).uniform_(math.log(cfg.aspect_jitter[0]), math.log(cfg.aspect_jitter[1])).item())
        crop_w = min(width, max(8, round(width * math.sqrt(area * ratio))))
        crop_h = min(height, max(8, round(height * math.sqrt(area / ratio))))
        if focus:
            smallest = 1 + int(torch.where(pixels > 0, pixels, pixels.max() + 1).argmin())
            ys, xs = torch.nonzero(labels == smallest, as_tuple=True)
            k = torch.randint(len(ys), ()).item()
            top = int(ys[k]) - int(torch.rand(()).item() * crop_h)
            left = int(xs[k]) - int(torch.rand(()).item() * crop_w)
        else:
            top = torch.randint(height - crop_h + 1, ()).item()
            left = torch.randint(width - crop_w + 1, ()).item()
        top, left = min(max(top, 0), height - crop_h), min(max(left, 0), width - crop_w)
        box = (top, left, crop_h, crop_w, [cfg.side, cfg.side])
        return TF.resized_crop(picture, *box, antialias=True), TF.resized_crop(labels, *box)


def _normalise() -> list:
    """Scale to floats and apply the statistics the pretrained encoder was trained with."""
    preset = EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()
    return [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=preset.mean, std=preset.std)]


def training_pipeline(cfg: StudyConfig) -> v2.Compose:
    """Object-aware crop, mirror and colour jitter, shared by all arms."""
    jitter = cfg.colour_jitter
    return v2.Compose([ObjectZoom(cfg), v2.RandomHorizontalFlip(),
                       v2.ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter), *_normalise()])


def plain_pipeline(cfg: StudyConfig) -> v2.Compose:
    """Evaluation transform: resize the whole picture to the input square, nothing random."""
    return v2.Compose([v2.Resize([cfg.side, cfg.side], antialias=True), *_normalise()])


class ScenePool(Dataset):
    """Pictures and label maps of one split, decoded once and kept in memory.

    Decoding once keeps the nine training runs from being limited by JPEG reading. In training mode
    an item is requested as (row, draw_seed) and the augmentation is a function of draw_seed alone.
    """

    def __init__(self, images: pd.DataFrame, label_maps: dict, ids: list[int], cfg: StudyConfig, training: bool):
        self.ids = list(ids)
        self.pictures = [np.array(Image.open(images.at[iid, "path"]).convert("RGB")) for iid in self.ids]
        self.label_maps = [label_maps[iid] for iid in self.ids]
        self.training = training
        self.pipeline = training_pipeline(cfg) if training else plain_pipeline(cfg)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, item):
        if not self.training:
            picture = tv_tensors.Image(torch.from_numpy(self.pictures[item]).permute(2, 0, 1))
            return self.pipeline(picture), torch.from_numpy(self.label_maps[item]), self.ids[item]
        row, draw_seed = item
        picture = tv_tensors.Image(torch.from_numpy(self.pictures[row]).permute(2, 0, 1))
        labels = tv_tensors.Mask(torch.from_numpy(self.label_maps[row]))
        outer_state = torch.get_rng_state()
        torch.manual_seed(draw_seed)
        try:
            picture, labels = self.pipeline(picture, labels)
        finally:
            torch.set_rng_state(outer_state)
        return picture.as_subclass(torch.Tensor), labels.as_subclass(torch.Tensor).long()


class PairedStream(Sampler):
    """Fixed sequence of (row, draw_seed) pairs that depends on the seed and on nothing else.

    Two arms trained with the same seed therefore see the same pictures in the same order with the
    same crops, however many loader workers are used.
    """

    def __init__(self, rows: list[int], draws: int, seed: int):
        rng = np.random.default_rng(seed)
        passes = -(-draws // len(rows))
        order = np.concatenate([rng.permutation(rows) for _ in range(passes)])[:draws]
        draw_seeds = rng.integers(0, 2**31 - 1, size=draws)
        self.items = list(zip(order.tolist(), draw_seeds.tolist()))

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)


def draw_rows(pool: ScenePool, cfg: StudyConfig) -> tuple[list[int], dict[str, int]]:
    """Row list for the training stream in which images with rarer classes are listed more often.

    A class seen in n images gets the factor round(sqrt(n_most_common / n)), limited by repeat_cap,
    and an image is listed as often as the largest factor among its classes. The counts come from
    the training pool, so nothing is typed in. Returns the rows and the factor of each class.
    """
    holds = np.array([[bool((m == label).any()) for label in range(1, len(CLASS_NAMES))] for m in pool.label_maps])
    n_images = holds.sum(axis=0)
    factor = np.minimum(cfg.repeat_cap, np.rint(np.sqrt(n_images.max() / np.maximum(n_images, 1)))).astype(int)
    rows = [row for row, present in enumerate(holds) for _ in range(int(factor[present].max()) if present.any() else 1)]
    return rows, dict(zip(FOREGROUND, factor.tolist()))


def keep_ragged(batch):
    """Collate for evaluation: stack the resized pictures, keep the label maps at their own sizes."""
    pictures, label_maps, ids = zip(*batch)
    return torch.stack([p.as_subclass(torch.Tensor) for p in pictures]), list(label_maps), list(ids)
