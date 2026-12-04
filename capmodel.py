"""Model side of the decoder width study: the EfficientNet-B0 trunk, a U-Net decoder whose channel
counts follow one width value, the loss, and the training routine shared by all arms."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from capdata import CLASS_NAMES, FOREGROUND, PairedStream, settings_digest
from capeval import as_percent, confusion_by_image, run_summary

STAGE_MULTIPLIERS = (4, 3, 2, 1)   # decoder channels per stage, deepest first, as multiples of the width


class EfficientTaps(nn.Module):
    """EfficientNet-B0 trunk that returns the last feature map at every resolution it passes through.

    The final 1x1 expansion of the classifier is left out because a decoder with skips has no use for it.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.stages = efficientnet_b0(weights=weights).features[:-1]
        self.taps, self.channels = [], []
        was_training = self.training
        self.eval()
        with torch.no_grad():
            signal, sizes = torch.zeros(1, 3, 64, 64), []
            for stage in self.stages:
                signal = stage(signal)
                sizes.append((signal.shape[-1], signal.shape[1]))
        self.train(was_training)
        for index, (size, channels) in enumerate(sizes):
            if index + 1 == len(sizes) or sizes[index + 1][0] != size:
                self.taps.append(index)
                self.channels.append(channels)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        maps = []
        for index, stage in enumerate(self.stages):
            x = stage(x)
            if index in self.taps:
                maps.append(x)
        return maps


class FuseStage(nn.Module):
    """Enlarge the deeper map to the skip resolution, join the two and mix them with two convolutions."""

    def __init__(self, deep: int, skip: int, out: int):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(deep + skip, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.SiLU(inplace=True),
            nn.Conv2d(out, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.SiLU(inplace=True))

    def forward(self, deep: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        deep = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.mix(torch.cat([deep, skip], dim=1))


class WidthUNet(nn.Module):
    """U-Net whose decoder channel counts are all multiples of one width. Nothing else is adjustable."""

    def __init__(self, width: int, pretrained: bool = True):
        super().__init__()
        self.width = width
        self.encoder = EfficientTaps(pretrained)
        skips = self.encoder.channels[:-1][::-1]
        stages, flowing = [], self.encoder.channels[-1]
        for skip, multiple in zip(skips, STAGE_MULTIPLIERS):
            stages.append(FuseStage(flowing, skip, multiple * width))
            flowing = multiple * width
        self.decoder = nn.ModuleList(stages)
        self.classify = nn.Conv2d(flowing, len(CLASS_NAMES), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.encoder(x)
        flowing = maps[-1]
        for stage, skip in zip(self.decoder, maps[:-1][::-1]):
            flowing = stage(flowing, skip)
        return F.interpolate(self.classify(flowing), size=x.shape[-2:], mode="bilinear", align_corners=False)

    def decoder_parameters(self):
        """Parameters that are new in this study: the fusion stages and the classifier."""
        return list(self.decoder.parameters()) + list(self.classify.parameters())


def parameter_counts(model: WidthUNet) -> dict[str, int]:
    """Number of weights in the encoder, in the decoder and in total, read from the model."""
    encoder = sum(p.numel() for p in model.encoder.parameters())
    decoder = sum(p.numel() for p in model.decoder_parameters())
    return {"encoder": encoder, "decoder": decoder, "total": encoder + decoder}


def overlap_loss(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy plus soft Dice with equal weight and no class weights.

    The Dice part is averaged over the classes present in the batch, so a class with few pixels
    counts as much as one with many without any hand-set weight.
    """
    scores = scores.float()
    cross_entropy = F.cross_entropy(scores, target)
    probs = scores.softmax(1)
    truth = F.one_hot(target, len(CLASS_NAMES)).permute(0, 3, 1, 2).float()
    joint = (probs * truth).sum((0, 2, 3))
    size = probs.sum((0, 2, 3)) + truth.sum((0, 2, 3))
    present = truth.sum((0, 2, 3)) > 0
    dice = (2 * joint[present] + 1) / (size[present] + 1)
    return cross_entropy + (1 - dice.mean())


def make_optimiser(model: WidthUNet, cfg):
    """AdamW with a lower rate for the pretrained encoder, decayed polynomially over all updates."""
    optimiser = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": cfg.lr_encoder},
                                   {"params": model.decoder_parameters(), "lr": cfg.lr_decoder}],
                                  weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.PolynomialLR(optimiser, total_iters=cfg.epochs * cfg.steps_per_epoch, power=cfg.poly_power)
    return optimiser, schedule


def _update(model, optimiser, schedule, scaler, pictures, target, device) -> float:
    """One gradient step. Mixed precision is used on the GPU only."""
    pictures, target = pictures.to(device, non_blocking=True), target.to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        scores = model(pictures)
    loss = overlap_loss(scores, target)
    optimiser.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimiser)
    scaler.update()
    schedule.step()
    return float(loss.detach())


def _stream_loader(train_pool, rows, draws: int, seed: int, cfg) -> DataLoader:
    """Loader over the fixed draw sequence of one seed."""
    return DataLoader(train_pool, batch_size=cfg.batch, sampler=PairedStream(rows, draws, seed),
                      num_workers=cfg.loader_workers, drop_last=True)


def _wait_for_gpu(device) -> None:
    """Timings on a GPU are only meaningful once queued work has finished."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_arm(width: int, cfg, train_pool, rows, val_pool, device) -> dict[str, float]:
    """Seconds per update and per validation pass for one width, measured on a few real batches."""
    warm_up = 2
    model = WidthUNet(width).to(device)
    optimiser, schedule = make_optimiser(model, cfg)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loader = _stream_loader(train_pool, rows, (cfg.pilot_steps + warm_up) * cfg.batch, cfg.split_seed, cfg)
    model.train()
    for step, (pictures, target) in enumerate(loader):
        if step == warm_up:
            _wait_for_gpu(device)
            started = time.perf_counter()
        _update(model, optimiser, schedule, scaler, pictures, target, device)
    _wait_for_gpu(device)
    per_update = (time.perf_counter() - started) / cfg.pilot_steps
    started = time.perf_counter()
    confusion_by_image(model, val_pool, cfg, device)
    _wait_for_gpu(device)
    return {"seconds_per_update": per_update, "seconds_per_validation": time.perf_counter() - started}


def epoch_line(record: dict) -> str:
    """One log line per epoch, used both while training and when a saved run is shown again."""
    classes = "  ".join(f"{name} {as_percent(record[name])}" for name in FOREGROUND)
    return (f"  epoch {record['epoch']:>3}  loss {record['train_loss']:.4f}  val IoU fg4 {as_percent(record['fg4'])}"
            f"  fg3 {as_percent(record['fg3'])}  |  {classes}  |  {record['seconds']:.0f} s")


def train_arm(arm: str, width: int, seed: int, cfg, train_pool, rows, val_pool, device,
              run_dir: Path, weights_path: Path, split_digest: str) -> dict:
    """Train one arm with one seed and keep the weights of the best validation epoch.

    A finished run on disk is reused only when its stored digest equals the digest of the current
    settings, arm, seed and split. In that case the saved epoch log is printed again in full.
    """
    digest = settings_digest(cfg, arm, width, seed, split_digest)
    history_file, confusion_file = run_dir / "history.json", run_dir / "val_confusion.npy"
    if history_file.exists() and weights_path.exists() and confusion_file.exists():
        saved = json.loads(history_file.read_text(encoding="utf-8"))
        if saved.get("digest") == digest and saved.get("finished"):
            print(f"{arm} seed {seed}: finished run with matching settings found, its saved log follows")
            for record in saved["epochs"]:
                print(epoch_line(record))
            return saved
    run_dir.mkdir(parents=True, exist_ok=True)
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    model = WidthUNet(width).to(device)
    optimiser, schedule = make_optimiser(model, cfg)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    batches = iter(_stream_loader(train_pool, rows, cfg.epochs * cfg.steps_per_epoch * cfg.batch, seed, cfg))
    history = {"arm": arm, "width": width, "seed": seed, "digest": digest, "device": device.type,
               "parameters": parameter_counts(model), "epochs": [], "finished": False}
    best = -1.0
    print(f"{arm} seed {seed}: training {cfg.epochs} epochs of {cfg.steps_per_epoch} updates")
    for epoch in range(1, cfg.epochs + 1):
        started = time.perf_counter()
        model.train()
        losses = [_update(model, optimiser, schedule, scaler, *next(batches), device) for _ in range(cfg.steps_per_epoch)]
        per_image = confusion_by_image(model, val_pool, cfg, device)
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), **run_summary(per_image),
                  "seconds": time.perf_counter() - started}
        history["epochs"].append(record)
        print(epoch_line(record))
        if epoch == 1 or record["fg4"] > best:
            best, history["best_epoch"] = record["fg4"], epoch
            torch.save({"state": model.state_dict(), "arm": arm, "width": width, "seed": seed, "epoch": epoch}, weights_path)
            np.save(confusion_file, per_image)
    history["finished"] = True
    history_file.write_text(json.dumps(history, indent=1), encoding="utf-8")
    return history


def load_weights(path: Path, device) -> tuple[WidthUNet, dict]:
    """Rebuild the model that a saved file describes and load its weights."""
    saved = torch.load(path, map_location=device, weights_only=True)
    model = WidthUNet(saved["width"], pretrained=False).to(device)
    model.load_state_dict(saved["state"])
    return model.eval(), {key: saved[key] for key in ("arm", "width", "seed", "epoch")}
