"""The small trained layer: a ridge ranker on a frozen pretrained model's features.

A photo's features are the model's pooled output and the mean of its patch
outputs, each scaled to length 1 and joined. The ridge is the one in baselines,
so they are taken relative to their camera's mean.
"""

import dataclasses
import functools
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from unseen_river import captions, store
from unseen_river.baselines import _Ranker, check_card

# backbone -> (Hugging Face model, commit)
BACKBONES = {
    "siglip2": ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"),
    "dinov2": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
}
SIZES = (224, 448)
BATCH = 32
LOADERS = 4  # threads that open and resize photos, so that the graphics card waits less
# The precision each device works in. Cached rows of the two are kept apart.
PRECISIONS = {"cuda": "float16", "cpu": "float32"}
# Cached features are kept under this number. Raise it whenever how a photo is
# prepared (photo_pixels) or how the features are joined (photo_features) changes.
FEATURES_VERSION = 1


@functools.cache
def _load(backbone: str, device: str):
    """The model that looks at photos, and the mean and spread it expects of their colors.

    On the graphics card ("cuda") it needs 12 GB free; "cpu" does without the card.
    """
    import torch

    if device == "cuda":
        check_card()
    model, mean, std = pretrained(backbone, BACKBONES[backbone][1], getattr(torch, PRECISIONS[device]))
    return model.to(device), mean, std


def pretrained(backbone: str, revision: str, dtype):
    """A new copy of the pinned model, and the mean and spread it expects of photos' colors."""
    from transformers import AutoImageProcessor, AutoModel

    name = BACKBONES[backbone][0]
    pinned = dict(revision=revision, token=False)
    processor = AutoImageProcessor.from_pretrained(name, **pinned)
    model = AutoModel.from_pretrained(name, use_safetensors=True, dtype=dtype, **pinned)
    if backbone == "siglip2":  # it has a text half too
        model = model.vision_model
    return model.eval(), processor.image_mean, processor.image_std


def photo_pixels(images: list[Image.Image], size: int, mean: list[float], std: list[float]) -> np.ndarray:
    """The whole of each photo resized to a square and normalized, as (photo, color, row, column)."""
    mean, std = np.array(mean, np.float32), np.array(std, np.float32)

    def normalized(image: Image.Image) -> np.ndarray:
        pixels = np.asarray(image.resize((size, size), Image.Resampling.BICUBIC), np.float32) / 255
        return (pixels - mean) / std

    if len(images) == 1:  # fine-tuning asks for one at a time, from threads of its own
        rows = [normalized(images[0])]
    else:
        with ThreadPoolExecutor(LOADERS) as pool:
            rows = list(pool.map(normalized, images))
    # Turned only after stacking: the model gets the numbers in this order in memory, and
    # the graphics card may round differently with another.
    return np.stack(rows).transpose(0, 3, 1, 2)


def photo_features(backbone: str, model, pixels):
    """Each photo's features, as a tensor, from pixels prepared by photo_pixels."""
    import torch

    # DINOv2 fits its position embeddings to the size by itself. SigLIP2 has to be asked.
    options = {"interpolate_pos_encoding": True} if backbone == "siglip2" else {}
    output = model(pixel_values=pixels, **options)
    patches = output.last_hidden_state
    if backbone == "dinov2":  # its first token stands for the whole photo, not a patch
        patches = patches[:, 1:]
    parts = (output.pooler_output.float(), patches.float().mean(dim=1))
    return torch.cat([torch.nn.functional.normalize(part, dim=1) for part in parts], dim=1)


def _embed(backbone: str, size: int, images: list[Image.Image], device: str) -> np.ndarray:
    import torch

    model, mean, std = _load(backbone, device)
    weights = next(model.parameters())
    pixels = torch.from_numpy(photo_pixels(images, size, mean, std)).to(weights.device, weights.dtype)
    with torch.inference_mode():
        return photo_features(backbone, model, pixels).cpu().numpy()


def features(cam_id: str, names: list[str], backbone: str, size: int, device: str = "cuda",
             masked: bool = True) -> np.ndarray:
    """One row of features for each of a camera's photos, in the order of names.

    The photos are the masked ones, or with masked=False the ones as downloaded,
    which only the caption check asks for.

    backbone is a key of BACKBONES, size one of SIZES and device "cuda" or "cpu",
    which is used only if asked for. Rows are kept in data/cache, so each photo is
    looked at once per model, size and precision. Raises FinalTestLocked for a
    final-test camera until the final test.
    """
    store.check_camera(cam_id)  # before any cached row is read
    if not names:
        raise ValueError(f"camera {cam_id} has no photos")
    if backbone not in BACKBONES:
        raise ValueError(f"no backbone {backbone!r}")
    if size not in SIZES:
        raise ValueError(f"size {size} is not one of {SIZES}")
    if device not in PRECISIONS:
        raise ValueError(f"no device {device!r}")
    model, revision = BACKBONES[backbone]
    photos = f"cover-{captions.COVER_VERSION}" if masked else "original"
    path = (store.derived() / "cache" / "features" / model.replace("/", "--") / revision
            / f"features-{FEATURES_VERSION}" / photos / str(size) / PRECISIONS[device] / f"{cam_id}.npz")
    saved = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as file:
            saved = dict(zip(file["names"].tolist(), file["features"]))
    missing = [name for name in names if name not in saved]
    batches = [missing[first:first + BATCH] for first in range(0, len(missing), BATCH)]
    with ThreadPoolExecutor(LOADERS) as pool:
        def opened(batch: list[str]) -> list:
            return [pool.submit(store.open_photo, cam_id, name, masked) for name in batch]

        coming = opened(batches[0]) if batches else []
        for number, batch in enumerate(batches):
            images = [photo.result() for photo in coming]
            coming = opened(batches[number + 1]) if number + 1 < len(batches) else []  # while the model works
            saved.update(zip(batch, _embed(backbone, size, images, device)))
    if missing:
        store.write_atomically(path, lambda file: np.savez(
            file, names=np.array(list(saved)), features=np.stack(list(saved.values()))))
    return np.stack([saved[name] for name in names])


class SmallLayer(_Ranker):
    """A ridge on the features of one backbone at one size."""

    _settings = ("backbone", "size", "penalty")

    def __init__(self, backbone: str, size: int, penalty: float, device: str = "cuda"):
        self.backbone, self.size, self.penalty, self.device = backbone, size, penalty, device

    def _features(self, cam, times, names, masked=True):
        return features(cam.cam_id, names, self.backbone, self.size, self.device, masked)

    def predict(self, cam: store.CameraRecord, masked: bool = True) -> np.ndarray:
        """With masked=False the layer, fitted on masked photos as always, is shown the originals."""
        return super().predict(cam, masked=masked)


def own_camera_reference(cam: store.CameraRecord, n_labeled: int = 32, *,
                         backbone: str, size: int, penalty: float, device: str = "cuda") -> np.ndarray:
    """What the layer can do with a few of the camera's own levels, for comparison.

    It is fitted on n_labeled of the camera's photos, chosen at random but the same
    on every run, and gives one number for each photo in order: NaN for those it
    was fitted on, which callers leave out before scoring.

    All numbers are NaN if it can't learn: fewer than two photos would be left to
    put in order, or the chosen photos all have the same level.
    """
    if n_labeled < 2:
        raise ValueError("n_labeled must be at least 2")
    nothing = np.full(len(cam.names), np.nan)
    if len(cam.names) < n_labeled + 2:
        return nothing
    random = np.random.default_rng(zlib.crc32(cam.cam_id.encode()))
    chosen = random.choice(len(cam.names), n_labeled, replace=False)
    labeled = dataclasses.replace(
        cam, times=cam.times[chosen], names=[cam.names[i] for i in chosen], levels=cam.levels[chosen], extra=[])
    if np.ptp(labeled.levels) == 0:
        return nothing
    method = SmallLayer(backbone, size, penalty, device)
    method.fit([labeled])
    predicted = method.predict(cam)
    predicted[chosen] = np.nan
    return predicted
