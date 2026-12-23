"""Fine-tuning: a pretrained vision model taught to put pairs of photos in order.

The model gives each photo one score, which means something only next to the
score of another photo from the same camera. It learns from pairs: two photos of
one training camera, and which of them the gauge says shows higher water.

train() keeps a run in one folder and saves it after every epoch, so a run that
is killed goes on from its last whole epoch and ends as if it had never stopped.
FineTuned() scores a camera's photos with a finished run.
"""

import collections
import contextlib
import dataclasses
import hashlib
import json
import math
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import safetensors.torch
import torch

from unseen_river import captions, small_layer, store
from unseen_river.baselines import check_card, local_day_of_year, training_photos
from unseen_river.score import close_date_mask

# Pairs
PAIRS_PER_CAMERA = 100  # in one epoch
LEAST_GAP = 0.05  # of the camera's level range; pairs with less between them aren't used

# Learning. Pairs in a batch, by photo size: few enough to stay under 12 GB of
# the card with either model and every block trained, and the same at 224 and 448
# so that comparing the two compares only the size.
BATCH_PAIRS = {224: 10, 448: 10, 504: 8, 512: 10}
HEAD_LR_MULTIPLE = 100  # the head starts from nothing, so it learns this much faster
WEIGHT_DECAY = 0.01
WARM_UP = 0.05  # of all steps
LARGEST_GRADIENT = 1.0

# Augmentation: the least share of width and height a crop keeps, and the most a
# photo's brightness and each of its colors are changed, up or down.
LEAST_CROP = 0.8
BRIGHTNESS = 0.15
COLOR = 0.05

PATCH = {"siglip2": 16, "dinov2": 14}  # pixels on a side; a photo has to divide into these
LOADERS = 8  # photos prepared at once
BATCHES_AHEAD = 3
CARD_LIMIT = 11.5 * 1024**3  # for tensors; what CUDA needs for itself comes on top

RUN_FILE = "run.json"
SCORES_FILE = "practice_scores.json"  # next to it: the run's scores on the practice cameras


@dataclasses.dataclass(frozen=True)
class Config:
    """trainable_blocks is how many of the last transformer blocks are trained; lr is their top learning rate.

    augment turns on every random change to the photos. With it, color=False keeps
    the crops and leaves out the changes of light and color.
    """

    backbone: str
    size: int
    lr: float
    trainable_blocks: int
    epochs: int
    augment: bool
    seed: int
    color: bool = True

    def __post_init__(self):
        if self.backbone not in small_layer.BACKBONES:
            raise ValueError(f"no backbone {self.backbone!r}")
        if self.size not in BATCH_PAIRS or self.size % PATCH[self.backbone]:
            raise ValueError(f"no size {self.size} for {self.backbone}")
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1")
        if not self.lr > 0:
            raise ValueError("lr must be above 0")


def _usable_pairs(cam: store.CameraRecord) -> tuple[np.ndarray, np.ndarray]:
    """The camera's close-date pairs and its other pairs, each as rows of two photo numbers.

    Only pairs with at least LEAST_GAP of the camera's level range between them count.
    """
    times, _, levels = training_photos(cam)
    i, j = np.triu_indices(len(levels), 1)
    gap = np.abs(levels[i] - levels[j])
    usable = (gap > 0) & (gap >= LEAST_GAP * np.ptp(levels)) if len(gap) else np.zeros(0, bool)
    pairs = np.stack([i, j], axis=1)[usable]
    close = close_date_mask(local_day_of_year(times, cam.lon))[pairs[:, 0], pairs[:, 1]]
    return pairs[close], pairs[~close]


class PairSampler:
    """Random pairs as (cam_id, i, j, i_is_higher), where i and j number the camera's training_photos.

    An epoch holds PAIRS_PER_CAMERA pairs of every camera, and half of all its
    pairs are close-date. A camera that has only one of the two kinds gives only
    that; the cameras that have both make up for it, all by the same amount.

    An epoch goes round the cameras, one pair from each before any gives another,
    so that a batch mixes cameras. It depends on the seed and its number alone.
    Going over the sampler itself gives epoch 1, epoch 2 and so on without end.
    """

    def __init__(self, cams: list[store.CameraRecord], seed: int):
        self.seed = seed
        self._cameras = []
        for cam in sorted(cams, key=lambda cam: cam.cam_id):
            close, far = _usable_pairs(cam)
            if len(close) or len(far):
                self._cameras.append((cam.cam_id, training_photos(cam)[2], close, far))
            else:
                warnings.warn(f"camera {cam.cam_id} is skipped: it has no usable pair of photos", stacklevel=2)
        if not self._cameras:
            raise ValueError("no camera has a usable pair of photos")
        everything = len(self._cameras) * PAIRS_PER_CAMERA
        only_close = sum(not len(far) for *_, far in self._cameras) * PAIRS_PER_CAMERA
        only_far = sum(not len(close) for *_, close, _ in self._cameras) * PAIRS_PER_CAMERA
        # Close-date pairs that the cameras with both kinds give between them.
        self._shared_close = min(max(everything // 2 - only_close, 0), everything - only_close - only_far)
        share = (only_close + self._shared_close) / everything
        if abs(share - 0.5) > 0.02:
            warnings.warn(f"{share:.0%} of the pairs are close-date, not half: "
                          "too many cameras have only one kind", stacklevel=2)

    def __len__(self) -> int:
        """Pairs in an epoch."""
        return len(self._cameras) * PAIRS_PER_CAMERA

    def epoch(self, number: int) -> list[tuple[str, int, int, bool]]:
        rng = np.random.default_rng([self.seed, number])
        both = [bool(len(close) and len(far)) for *_, close, far in self._cameras]
        each, left_over = divmod(self._shared_close, max(sum(both), 1))
        one_more = iter(rng.permutation(sum(both)) < left_over)
        drawn = []
        for has_both, (_, _, close, far) in zip(both, self._cameras):
            if has_both:
                n_close = each + int(next(one_more))
            else:
                n_close = PAIRS_PER_CAMERA if len(close) else 0
            chosen = [pool[rng.choice(len(pool), n, replace=n > len(pool))]
                      for pool, n in ((close, n_close), (far, PAIRS_PER_CAMERA - n_close)) if n]
            drawn.append(rng.permuted(rng.permutation(np.concatenate(chosen)), axis=1))
        pairs = []
        for turn in range(PAIRS_PER_CAMERA):
            for which in rng.permutation(len(self._cameras)):
                cam_id, levels = self._cameras[which][:2]
                i, j = drawn[which][turn].tolist()
                pairs.append((cam_id, i, j, bool(levels[i] > levels[j])))
        return pairs

    def __iter__(self):
        number = 1
        while True:
            yield from self.epoch(number)
            number += 1


def pair_loss(score_a: torch.Tensor, score_b: torch.Tensor, a_higher: torch.Tensor) -> torch.Tensor:
    """softplus(-(higher photo's score - lower photo's score)), averaged over the pairs."""
    lead = torch.where(a_higher, score_a - score_b, score_b - score_a)
    return torch.nn.functional.softplus(-lead).mean()


class RiverRanker(torch.nn.Module):
    """One score per photo: a linear head on the features that the small layer uses too.

    Of the backbone, the last trainable_blocks blocks, the final norm and the
    pooling head (SigLIP2 has one, DINOv2 doesn't) are trained. The rest is frozen.
    """

    def __init__(self, backbone: str, trainable_blocks: int, revision: str | None = None):
        super().__init__()
        self.name = backbone
        # Neither model has dropout, so there is no training mode to turn on.
        self.backbone, self.mean, self.std = small_layer.pretrained(
            backbone, revision or small_layer.BACKBONES[backbone][1], torch.float32)
        if backbone == "siglip2":
            blocks, last = self.backbone.encoder.layers, [self.backbone.post_layernorm, self.backbone.head]
        else:
            blocks, last = self.backbone.encoder.layer, [self.backbone.layernorm]
        if not 0 <= trainable_blocks <= len(blocks):
            raise ValueError(f"trainable_blocks is {trainable_blocks}, but {backbone} has {len(blocks)} blocks")
        self.backbone.requires_grad_(False)
        for part in [*blocks[len(blocks) - trainable_blocks:], *last]:
            part.requires_grad_(True)
        # No constant term: it would cancel in every pair. It starts with no opinion.
        self.head = torch.nn.Linear(2 * last[0].normalized_shape[0], 1, bias=False)
        torch.nn.init.zeros_(self.head.weight)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        features = small_layer.photo_features(self.name, self.backbone, pixels)
        # The head runs in float32, because half precision would give close photos the same score.
        # Only the head does: in training the features come out of a bfloat16 pass, and
        # SigLIP2's pooled one arrives already rounded to bfloat16.
        with torch.autocast(pixels.device.type, enabled=False):
            return self.head(features.float()).squeeze(1)


def _prepare(cam_id: str, name: str, size: int, mean, std, crop=None, gains=None, masked=True) -> np.ndarray:
    """One photo, covered unless masked is False, as the model wants it.

    crop is (kept share of width and height, how far right, how far down), all
    from 0 to 1, and gains multiply red, green and blue.
    """
    image = store.open_photo(cam_id, name, masked)
    if crop is not None:
        keep, right, down = crop
        width, height = round(image.width * keep), round(image.height * keep)
        left, top = round((image.width - width) * right), round((image.height - height) * down)
        image = image.crop((left, top, left + width, top + height))
        table = np.clip(np.outer(gains, np.arange(256)).round(), 0, 255).astype(int)
        image = image.point(table.ravel().tolist())
    return small_layer.photo_pixels([image], size, mean, std)[0]


def _batches(config: Config, cams: list[store.CameraRecord], pairs: list[tuple], epoch: int, mean, std):
    """The pairs in batches of (first photos, second photos, first is higher), as arrays.

    Every random change is drawn before a photo is opened, so it doesn't matter
    in what order the loaders finish.
    """
    names = {cam.cam_id: training_photos(cam)[1] for cam in cams}
    rng = np.random.default_rng([config.seed, epoch, 1])  # not the sampler's stream
    batch_pairs = BATCH_PAIRS[config.size]

    def load(batch, pool):
        """The batch's photos, being prepared: all first ones, then all second ones."""
        changes = []
        for _ in batch:
            crop = (rng.uniform(LEAST_CROP, 1), *rng.uniform(0, 1, 2))
            light = rng.uniform(1 - BRIGHTNESS, 1 + BRIGHTNESS, (2, 1)) * rng.uniform(1 - COLOR, 1 + COLOR, (2, 3))
            changes.append((crop, light))
        return [pool.submit(_prepare, pair[0], names[pair[0]][pair[1 + side]], config.size, mean, std,
                            *((crop, light[side] if config.color else np.ones(3)) if config.augment else ()))
                for side in (0, 1) for pair, (crop, light) in zip(batch, changes)]

    def ready():
        batch, photos = waiting.popleft()
        pixels = np.stack([photo.result() for photo in photos])
        return pixels[:len(batch)], pixels[len(batch):], np.array([higher for *_, higher in batch])

    waiting = collections.deque()
    with ThreadPoolExecutor(LOADERS) as pool:
        for first in range(0, len(pairs), batch_pairs):
            batch = pairs[first:first + batch_pairs]
            waiting.append((batch, load(batch, pool)))
            if len(waiting) > BATCHES_AHEAD:
                yield ready()
        while waiting:
            yield ready()


def _rate(step: int, steps: int) -> float:
    """The share of the top learning rate at a step: a short climb, then half a cosine down."""
    climb = max(1, round(WARM_UP * steps))
    if step < climb:
        return (step + 1) / climb
    return (1 + math.cos(math.pi * (step - climb + 1) / (steps - climb + 1))) / 2


def fingerprint(cams: list[store.CameraRecord]) -> str:
    """The same for the same cameras, photos and levels, in whatever order the cameras come."""
    photos = []
    for cam in sorted(cams, key=lambda cam: cam.cam_id):
        times, names, levels = training_photos(cam)
        photos.append([cam.cam_id, cam.lon, times.astype(str).tolist(), names, levels.tolist()])
    return hashlib.sha256(json.dumps(photos).encode()).hexdigest()


def run_settings(config: Config, cams: list[store.CameraRecord]) -> dict:
    """Everything that decides how a run turns out."""
    return dict(
        config=dataclasses.asdict(config), revision=small_layer.BACKBONES[config.backbone][1],
        cameras=fingerprint(cams), cover_version=captions.COVER_VERSION,
        pairs_per_camera=PAIRS_PER_CAMERA, least_gap=LEAST_GAP, batch_pairs=BATCH_PAIRS[config.size],
        head_lr_multiple=HEAD_LR_MULTIPLE, weight_decay=WEIGHT_DECAY, warm_up=WARM_UP,
        largest_gradient=LARGEST_GRADIENT, least_crop=LEAST_CROP, brightness=BRIGHTNESS, color=COLOR)


def _weights_file(out: Path, epoch: int) -> Path:
    return out / f"epoch-{epoch}.safetensors"


def saved_weights(out: Path) -> Path:
    """The weights of the last epoch saved in a run's folder."""
    return _weights_file(out, store.read_object(out / RUN_FILE, "epoch")["epoch"])


def _optimizer_file(out: Path, epoch: int) -> Path:
    return out / f"epoch-{epoch}.optimizer.pt"


def _save(out: Path, run: dict, model: RiverRanker, optimizer: torch.optim.Optimizer) -> None:
    """Save the epoch that run names. Writing run.json is what makes it count.

    The learning rate follows from the epoch, so it isn't saved. After the last
    epoch there is nothing to go on with, and the optimizer isn't saved either.
    """
    epoch = run["epoch"]
    store.write_atomically(_weights_file(out, epoch),
                           lambda file: file.write(safetensors.torch.save(model.state_dict())))
    if epoch < run["config"]["epochs"]:
        store.write_atomically(_optimizer_file(out, epoch), lambda file: torch.save(optimizer.state_dict(), file))
    store.write_json(out / RUN_FILE, run)
    for path in out.glob("epoch-*"):
        if not path.name.startswith(f"epoch-{epoch}."):
            with contextlib.suppress(PermissionError):  # open elsewhere: the next epoch deletes it
                path.unlink()


def _use_card() -> None:
    """Check that the graphics card has 12 GB free, and keep this process to CARD_LIMIT of it."""
    check_card()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, CARD_LIMIT / total))


def train(config: Config, train_cams: list[store.CameraRecord], out: Path, device: str = "cuda") -> Path:
    """Fine-tune on the training cameras, in the folder out, and return out, for FineTuned.

    A run that was stopped goes on after its last saved epoch, and a finished one
    is left as it is. Raises ValueError if out holds a run with a different
    config, other cameras or other settings, or if a camera isn't a training one.
    On the graphics card ("cuda") it needs 12 GB free and uses no more.
    """
    for cam in train_cams:
        if store.group_of(cam.cam_id) != "train":
            raise ValueError(f"{cam.cam_id} is not a training camera")
    settings = run_settings(config, train_cams)
    run = store.read_json(out / RUN_FILE, settings | dict(epoch=0, history=[]))
    changed = [key for key in settings if run.get(key) != settings[key]]
    if changed:
        raise ValueError(
            f"{out} holds a run with a different {', '.join(changed)}: move that folder aside and run again")
    if run["epoch"] == config.epochs:
        print(f"{out.name}: finished already", flush=True)
        return out
    if device == "cuda":
        _use_card()
    try:
        _train(config, train_cams, out, run, device)
    except torch.OutOfMemoryError as error:
        raise RuntimeError(
            f"the graphics card ran out of memory with {BATCH_PAIRS[config.size]} pairs at size {config.size}: "
            f"lower that number in finetune.BATCH_PAIRS, move {out} and every other run folder at this size "
            "aside, and run again") from error
    return out


def _train(config: Config, cams: list[store.CameraRecord], out: Path, run: dict, device: str) -> None:
    sampler = PairSampler(cams, config.seed)
    model = RiverRanker(config.backbone, config.trainable_blocks).to(device)
    trained = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        dict(params=trained, top_lr=config.lr),
        dict(params=list(model.head.parameters()), top_lr=config.lr * HEAD_LR_MULTIPLE),
    ], weight_decay=WEIGHT_DECAY)
    if run["epoch"]:
        model.load_state_dict(safetensors.torch.load_file(_weights_file(out, run["epoch"]), device=device))
        optimizer.load_state_dict(
            torch.load(_optimizer_file(out, run["epoch"]), map_location=device, weights_only=True))
    steps_per_epoch = -(-len(sampler) // BATCH_PAIRS[config.size])

    for epoch in range(run["epoch"] + 1, config.epochs + 1):
        started, total = time.perf_counter(), 0.0
        pairs = sampler.epoch(epoch)
        batches = _batches(config, cams, pairs, epoch, model.mean, model.std)
        for step, (first, second, higher) in enumerate(batches, (epoch - 1) * steps_per_epoch):
            for group in optimizer.param_groups:
                group["lr"] = group["top_lr"] * _rate(step, config.epochs * steps_per_epoch)
            pixels = torch.from_numpy(np.concatenate([first, second])).to(device)
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                score_a, score_b = model(pixels).chunk(2)
            loss = pair_loss(score_a, score_b, torch.from_numpy(higher).to(device))
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError(f"the loss is {value} at step {step}, in epoch {epoch}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*trained, model.head.weight], LARGEST_GRADIENT)
            optimizer.step()
            total += value * len(higher)
        history = dict(loss=total / len(pairs), seconds=time.perf_counter() - started)
        run = run | dict(epoch=epoch, history=[*run["history"], history])
        _save(out, run, model, optimizer)
        print(f"{out.name}: epoch {epoch} of {config.epochs}, training loss {history['loss']:.4f}, "
              f"{history['seconds']:.0f} s", flush=True)


class FineTuned:
    """A finished run of train(). predict gives one number per photo: higher is higher water."""

    def __init__(self, checkpoint: Path, device: str = "cuda"):
        run = json.loads((checkpoint / RUN_FILE).read_bytes())
        self.config = Config(**run["config"])
        if run["epoch"] != self.config.epochs:
            raise ValueError(f"{checkpoint} holds {run['epoch']} of {self.config.epochs} epochs: finish it first")
        if device == "cuda":
            _use_card()
        self.device = device
        model = RiverRanker(self.config.backbone, self.config.trainable_blocks, run["revision"])
        model.load_state_dict(safetensors.torch.load_file(_weights_file(checkpoint, run["epoch"])))
        self._model = model.to(device)

    def predict(self, cam: store.CameraRecord, masked: bool = True) -> np.ndarray:
        """With masked=False the model is shown the photos as downloaded."""
        if not cam.names:
            raise ValueError(f"camera {cam.cam_id} has no photos")
        scores = []
        with ThreadPoolExecutor(LOADERS) as pool, torch.inference_mode():
            for first in range(0, len(cam.names), small_layer.BATCH):
                photos = pool.map(lambda name: _prepare(
                    cam.cam_id, name, self.config.size, self._model.mean, self._model.std, masked=masked),
                    cam.names[first:first + small_layer.BATCH])
                pixels = torch.from_numpy(np.stack(list(photos))).to(self.device)
                scores.append(self._model(pixels).double().cpu().numpy())
        return np.concatenate(scores)
