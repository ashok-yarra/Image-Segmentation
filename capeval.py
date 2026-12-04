"""Scoring and inference for the decoder width study: per-image confusion matrices at the original
resolution, class scores from summed counts, the paired bootstrap and overlays."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from matplotlib.patches import Patch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision import tv_tensors

from capdata import CLASS_NAMES, FOREGROUND, keep_ragged, plain_pipeline

THREE_CLASS = tuple(name for name in FOREGROUND if name != "clock")
_PALETTE = sns.color_palette("colorblind")
CLASS_COLOURS = dict(zip(CLASS_NAMES, [(0.16, 0.16, 0.16), _PALETTE[3], _PALETTE[0], _PALETTE[2], _PALETTE[8]]))


def as_percent(value: float, digits: int = 1) -> str:
    """Format a share as a percentage, or n/a when it is undefined."""
    return "n/a" if value is None or np.isnan(value) else f"{100 * value:.{digits}f}"


@torch.no_grad()
def labels_at_size(model, pictures: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Predict, enlarge the class scores to the requested size and take the best class per pixel."""
    scores = model(pictures)
    return F.interpolate(scores, size=(height, width), mode="bilinear", align_corners=False).argmax(1)


@torch.no_grad()
def confusion_by_image(model, pool, cfg, device) -> np.ndarray:
    """One confusion matrix per image (rows truth, columns prediction), counted on the original pixels."""
    model.eval()
    k = len(CLASS_NAMES)
    loader = DataLoader(pool, batch_size=cfg.batch, shuffle=False, collate_fn=keep_ragged)
    tables = []
    for pictures, label_maps, _ in loader:
        scores = model(pictures.to(device))
        for row, truth in enumerate(label_maps):
            truth = truth.to(device).long()
            guess = F.interpolate(scores[row:row + 1], size=truth.shape, mode="bilinear", align_corners=False).argmax(1)[0]
            tables.append(torch.bincount(truth.ravel() * k + guess.ravel(), minlength=k * k).reshape(k, k).cpu().numpy())
    return np.stack(tables).astype(np.int64)


def class_scores(counts: np.ndarray) -> pd.DataFrame:
    """IoU, Dice, precision and recall per class from one summed confusion matrix.

    A class with no true pixels has no defined score, so its row is NaN instead of zero.
    """
    counts = counts.astype(np.float64)
    hit = np.diag(counts)
    truth, guess = counts.sum(1), counts.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        table = pd.DataFrame({"iou": hit / (truth + guess - hit), "dice": 2 * hit / (truth + guess),
                              "precision": hit / guess, "recall": hit / truth}, index=list(CLASS_NAMES))
    table.loc[truth == 0, :] = np.nan
    table["truth_px"], table["predicted_px"] = truth.astype(np.int64), guess.astype(np.int64)
    return table


def _mean_defined(values) -> float:
    """Mean over the defined entries, NaN when none is defined."""
    values = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def foreground_means(table: pd.DataFrame, column: str = "iou") -> dict[str, float]:
    """Macro means over the four target classes and over person, car and chair only."""
    return {"fg4": _mean_defined(table.loc[list(FOREGROUND), column]),
            "fg3": _mean_defined(table.loc[list(THREE_CLASS), column])}


def run_summary(per_image: np.ndarray) -> dict[str, float]:
    """Headline numbers of one run: class IoU and the two foreground means, from summed counts."""
    table = class_scores(per_image.sum(0))
    return {**foreground_means(table), **{name: float(table.at[name, "iou"]) for name in FOREGROUND}}


def image_scores(per_image: np.ndarray) -> np.ndarray:
    """Mean IoU per image over the target classes that the image really contains."""
    hit = np.diagonal(per_image, axis1=1, axis2=2).astype(np.float64)
    truth, guess = per_image.sum(2), per_image.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = hit / (truth + guess - hit)
    iou[truth == 0] = np.nan
    fg = iou[:, 1:]
    return np.array([_mean_defined(row) for row in fg])


def _stacked_iou(counts: np.ndarray) -> np.ndarray:
    """IoU per class for an array of confusion matrices with shape (..., k, k)."""
    hit = np.diagonal(counts, axis1=-2, axis2=-1)
    truth, guess = counts.sum(-1), counts.sum(-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = hit / (truth + guess - hit)
    return np.where(truth == 0, np.nan, iou)


def _metric_columns(iou: np.ndarray) -> dict[str, np.ndarray]:
    """Average class IoU over seeds (second to last axis) and form the reported metrics."""
    per_class = iou.mean(axis=-2)
    columns = {name: per_class[..., CLASS_NAMES.index(name)] for name in FOREGROUND}
    columns["fg4"] = np.mean([columns[name] for name in FOREGROUND], axis=0)
    columns["fg3"] = np.mean([columns[name] for name in THREE_CLASS], axis=0)
    return columns


def paired_bootstrap(first: np.ndarray, second: np.ndarray, reps: int, seed: int) -> pd.DataFrame:
    """Image-level paired bootstrap of second minus first.

    Both inputs have shape (seeds, images, k, k) over the same images. Each replicate redraws the
    images with replacement, uses the same draw for both arms and all seeds, sums the counts and
    averages the IoU over seeds. The interval therefore reflects which images happened to be in
    the test split, given the seeds that were trained.
    """
    rng = np.random.default_rng(seed)
    n_images = first.shape[1]
    draws = rng.integers(0, n_images, size=(reps, n_images))
    weights = np.stack([np.bincount(d, minlength=n_images) for d in draws]).astype(np.float64)
    resampled = {tag: _metric_columns(_stacked_iou(np.einsum("rn,snij->rsij", weights, arm.astype(np.float64))))
                 for tag, arm in (("first", first), ("second", second))}
    observed = {tag: _metric_columns(_stacked_iou(arm.sum(1).astype(np.float64))) for tag, arm in (("first", first), ("second", second))}
    rows = []
    for metric in ("fg4", "fg3", *FOREGROUND):
        delta = resampled["second"][metric] - resampled["first"][metric]
        delta = delta[np.isfinite(delta)]
        low, high = np.percentile(delta, [2.5, 97.5]) if len(delta) else (np.nan, np.nan)
        rows.append({"metric": metric, "difference": float(observed["second"][metric] - observed["first"][metric]),
                     "ci_low": float(low), "ci_high": float(high),
                     "share_positive": float((delta > 0).mean()) if len(delta) else float("nan"), "replicates": reps})
    return pd.DataFrame(rows)


def colour_map(label_map: np.ndarray) -> np.ndarray:
    """RGB picture of a label map in the class colours."""
    table = (np.array([CLASS_COLOURS[name] for name in CLASS_NAMES]) * 255).astype(np.uint8)
    return table[label_map]


def blend(picture: np.ndarray, label_map: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """Picture with the predicted target classes tinted, background pixels left as they are."""
    tinted = picture.astype(np.float32)
    marked = label_map > 0
    tinted[marked] = (1 - strength) * tinted[marked] + strength * colour_map(label_map)[marked]
    return tinted.astype(np.uint8)


def legend_handles() -> list[Patch]:
    """One coloured patch per target class for figure legends."""
    return [Patch(color=CLASS_COLOURS[name], label=name) for name in FOREGROUND]


@torch.no_grad()
def predict_array(model, picture: np.ndarray, cfg, device) -> np.ndarray:
    """Label map for one RGB array, at the size of that array."""
    model.eval()
    prepared = plain_pipeline(cfg)(tv_tensors.Image(torch.from_numpy(picture).permute(2, 0, 1)))
    batch = prepared.as_subclass(torch.Tensor).unsqueeze(0).to(device)
    return labels_at_size(model, batch, *picture.shape[:2])[0].cpu().numpy().astype(np.uint8)


def read_upright(path) -> np.ndarray:
    """Open a picture file as an RGB array, turned the way its orientation tag says it should be viewed."""
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def segment_image(path, model, cfg, device, out_dir) -> np.ndarray:
    """Segment any picture file.

    The picture is turned upright, passed through the evaluation transform, and the prediction is
    brought back to the original size. A label PNG (values 0 to 4) and an overlay with a class
    legend are written to out_dir. The label map is returned.
    """
    path, out_dir = Path(path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    picture = read_upright(path)
    label_map = predict_array(model, picture, cfg, device)
    Image.fromarray(label_map).save(out_dir / f"{path.stem}_labels.png")
    fig, ax = plt.subplots(figsize=(6, 6 * picture.shape[0] / picture.shape[1]))
    ax.imshow(blend(picture, label_map))
    ax.set_axis_off()
    ax.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=len(FOREGROUND), frameon=False)
    fig.savefig(out_dir / f"{path.stem}_overlay.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return label_map
