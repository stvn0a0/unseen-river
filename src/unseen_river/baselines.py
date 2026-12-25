"""The simple methods the trained model has to beat.

Every method has fit(train) on a list of camera records and predict(cam), which
gives one number for each of the camera's photos, in the record's order. Only
the order of the numbers means anything: higher is higher water. predict never
looks at the camera's levels.

The ones that learn use a ridge fit to each photo's rank within its own camera,
on the camera's photos and, for training cameras, its extremes too. Every camera
counts the same in a fit, however many photos it has.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from unseen_river import captions, store

# Photos' days of the year are turned into angles of a year this long.
YEAR = 365.25
WATER_MODEL = "microsoft/beit-large-finetuned-ade-640-640"
WATER_REVISION = "a38fe98baf3d5a6f69fa1a07a62b698780e5dcb1"
WATER_NAMES = ("water", "sea", "river", "lake")
NEEDED_MEMORY = 12 * 1024**3


def rank_target(levels: np.ndarray) -> np.ndarray:
    """Each level's rank, from -0.5 for the lowest to 0.5 for the highest.

    Equal levels share the average of their ranks. A single level gets 0.
    """
    _, which, counts = np.unique(levels, return_inverse=True, return_counts=True)
    if len(levels) < 2:
        return np.zeros(len(levels))
    ranks = np.cumsum(counts) - (counts + 1) / 2
    return ranks[which] / (len(levels) - 1) - 0.5


def local_day_of_year(times: np.ndarray, lon: float) -> np.ndarray:
    """The day of the year (1 January is 1) at the camera by the sun: UTC + lon/15 hours."""
    local = times.astype("datetime64[s]") + np.timedelta64(round(lon * 240), "s")
    return (local.astype("datetime64[D]") - local.astype("datetime64[Y]")).astype(int) + 1


def season_features(times: np.ndarray, lon: float) -> np.ndarray:
    """Sine and cosine of the day of the year, once and twice a year.

    The day is the one at the camera by the sun.
    """
    angle = local_day_of_year(times, lon) / YEAR * 2 * np.pi
    return np.stack([np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)], axis=1)


class CardBusy(RuntimeError):
    """Another job holds too much of the graphics card's memory for now."""


def check_card() -> None:
    """Raise unless there is a graphics card with 12 GB free before this process first uses it.

    With a card but less memory free it raises CardBusy.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no graphics card: ask for device='cpu' to do without it")
    if not torch.cuda.memory_reserved() and torch.cuda.mem_get_info()[0] < NEEDED_MEMORY:
        raise CardBusy("less than 12 GB free on the graphics card: wait for the other job")


def training_photos(cam: store.CameraRecord) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Times, names and levels of the photos a method learns from: the camera's own, then its extremes."""
    return (np.concatenate([cam.times, np.array([s.time for s in cam.extra], dtype="datetime64[s]")]),
            cam.names + [s.name for s in cam.extra],
            np.concatenate([cam.levels, [s.level for s in cam.extra]]))


def _ridge(X: np.ndarray, y: np.ndarray, weights: np.ndarray, penalty: float) -> np.ndarray:
    weighted = X * weights[:, None]
    return np.linalg.solve(weighted.T @ X + penalty * np.eye(X.shape[1]), weighted.T @ y)


class _Ranker:
    """A ridge fit on features taken relative to their camera's mean.

    Each feature is divided by its typical size over the training photos, and by
    the square root of the number of features.
    """

    penalty = 1.0
    _settings = ("penalty",)  # what has to be the same for a saved fit to be of use
    _needed = ("_divisor", "_coefficients")  # of the fit, to predict

    def _made_for(self) -> str:
        return json.dumps([type(self).__name__, {name: getattr(self, name) for name in self._settings}])

    def save_fit(self, path: Path) -> None:
        """Save what predict needs, without pickle."""
        found = {name: getattr(self, name) for name in self._needed}
        store.write_atomically(path, lambda file: np.savez(file, made_for=np.array(self._made_for()), **found))

    def load_fit(self, path: Path) -> None:
        """Take a fit from save_fit instead of fitting. Raises ValueError if the method or a setting was another."""
        with np.load(path, allow_pickle=False) as file:
            if file["made_for"].item() != self._made_for():
                raise ValueError(f"{path} holds another method's fit: {file['made_for'].item()}, "
                                 f"not {self._made_for()}")
            for name in self._needed:
                setattr(self, name, file[name])

    def _features(self, cam: store.CameraRecord, times: np.ndarray, names: list[str]) -> np.ndarray:
        raise NotImplementedError

    def _relative(self, cam: store.CameraRecord, times: np.ndarray, names: list[str], **which) -> np.ndarray:
        if not names:
            raise ValueError(f"camera {cam.cam_id} has no photos")
        rows = self._features(cam, times, names, **which)
        return rows - rows.mean(axis=0)

    def fit(self, train: list[store.CameraRecord]) -> None:
        features, targets = [], []
        for cam in train:
            times, names, levels = training_photos(cam)
            features.append(self._relative(cam, times, names))
            targets.append(rank_target(levels))
        counts = np.array([len(t) for t in targets])
        # A photo's weight is 1 when all cameras have the same number of photos.
        self._weights = np.repeat(counts.mean() / counts, counts)
        X = np.vstack(features)
        size = np.sqrt(np.average(X**2, axis=0, weights=self._weights)) + 1e-9
        self._divisor = size * np.sqrt(X.shape[1])
        self._X = X / self._divisor
        self._y = np.concatenate(targets)
        self._coefficients = _ridge(self._X, self._y, self._weights, self.penalty)

    def predict(self, cam: store.CameraRecord, **which) -> np.ndarray:
        rows = self._relative(cam, cam.times, cam.names, **which)
        return rows / self._divisor @ self._coefficients_for(cam)

    def _coefficients_for(self, cam: store.CameraRecord) -> np.ndarray:
        return self._coefficients


class Season(_Ranker):
    """Time of year only."""

    def _features(self, cam, times, names):
        return season_features(times, cam.lon)


def _km(lat: float, lon: float, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Great-circle distances from one point to others."""
    lat, lon, lats, lons = map(np.radians, (lat, lon, lats, lons))
    a = np.sin((lats - lat) / 2) ** 2 + np.cos(lat) * np.cos(lats) * np.sin((lons - lon) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


class SeasonNear(Season):
    """Time of year, fitted anew for each camera with nearby training cameras weighing more.

    A camera `km` away counts exp(-1/2) as much as one at the same spot.
    """

    penalty = 0.1
    _settings = ("penalty", "km")
    _needed = ("_divisor", "_X", "_y", "_weights", "_lats", "_lons")

    def __init__(self, km: float = 500):
        self.km = km

    def fit(self, train: list[store.CameraRecord]) -> None:
        super().fit(train)
        counts = [len(cam.levels) + len(cam.extra) for cam in train]
        self._lats = np.repeat([cam.lat for cam in train], counts)
        self._lons = np.repeat([cam.lon for cam in train], counts)

    def _coefficients_for(self, cam):
        near = np.exp(-((_km(cam.lat, cam.lon, self._lats, self._lons) / self.km) ** 2) / 2)
        return _ridge(self._X, self._y, self._weights * near, self.penalty)


class Brightness(_Ranker):
    """Brightness, its spread and the three color balances of the masked photo."""

    def _features(self, cam, times, names):
        rows = []
        for name in names:
            small = store.open_photo(cam.cam_id, name, masked=True).resize((64, 64))
            pixels = np.asarray(small, dtype=np.float32) / 255
            mean = pixels.mean()
            colors = pixels.mean(axis=(0, 1)) / max(mean, 1e-9)
            rows.append([mean, pixels.std(), *colors])
        return np.array(rows, dtype=float)


def water_labels(id2label: dict[int, str]) -> list[int]:
    """The model's numbers for the labels in WATER_NAMES. Raises ValueError if one is missing."""
    missing = set(WATER_NAMES) - set(id2label.values())
    if missing:
        raise ValueError(f"the model has no label {', '.join(sorted(missing))}")
    return sorted(number for number, label in id2label.items() if label in WATER_NAMES)


class BeitSegmenter:
    """The share of a photo's pixels that an off-the-shelf model labels as water.

    The model is loaded at the first photo, in half precision on the graphics
    card. That needs 12 GB of its memory free; device="cpu" does without it.

    Calling it does a photo in one go. prepare() is the part that runs on the
    processor and share() the rest, so that the next photo can be prepared on
    another thread while the graphics card looks at this one.
    """

    name = WATER_MODEL
    revision = WATER_REVISION

    def __init__(self, device: str = "cuda"):
        self.device = device
        self._model = None

    def _load(self) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        if self.device == "cuda":
            check_card()
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        pinned = dict(revision=WATER_REVISION, token=False)
        self._processor = AutoImageProcessor.from_pretrained(WATER_MODEL, **pinned)
        model = AutoModelForSemanticSegmentation.from_pretrained(
            WATER_MODEL, use_safetensors=True, dtype=dtype, **pinned)
        self._water = water_labels(model.config.id2label)
        self._model = model.to(self.device).eval()

    def __call__(self, image: Image.Image) -> float:
        return self.share(self.prepare(image))

    def prepare(self, image: Image.Image) -> tuple:
        """What share() needs of a photo. Never on two threads at once: the first call loads the model."""
        if self._model is None:
            self._load()
        return self._processor(images=image, return_tensors="pt"), (image.height, image.width)

    def share(self, prepared: tuple) -> float:
        import torch

        inputs, height_and_width = prepared
        inputs = inputs.to(self.device, self._model.dtype)
        with torch.inference_mode():
            outputs = self._model(**inputs)
        [labels] = self._processor.post_process_semantic_segmentation(outputs, target_sizes=[height_and_width])
        water = torch.isin(labels, torch.tensor(self._water, device=labels.device))
        return water.float().mean().item()


class WaterAmount:
    """The share of the masked photo that is water. Nothing is fitted.

    segmenter(image) gives the share, and segmenter.name and segmenter.revision
    say which model it is. If it has prepare() and share() too, as BeitSegmenter
    does, the next photo is prepared while it looks at one. Shares are kept in
    data/cache, so each photo is looked at once per model.
    """

    def __init__(self, segmenter=None):
        self.segmenter = segmenter or BeitSegmenter()

    def fit(self, train: list[store.CameraRecord]) -> None:
        pass

    def predict(self, cam: store.CameraRecord) -> np.ndarray:
        store.check_camera(cam.cam_id)  # before any cached share is read
        folder = (store.derived() / "cache" / "water_amount" / self.segmenter.name.replace("/", "--")
                  / self.segmenter.revision / f"cover-{captions.COVER_VERSION}" / cam.cam_id)
        shares = {name: store.read_json(folder / f"{name}.json", None) for name in cam.names}
        missing = [name for name, share in shares.items() if share is None]
        in_two = hasattr(self.segmenter, "prepare")

        def ready(name: str):
            image = store.open_photo(cam.cam_id, name, masked=True)
            return self.segmenter.prepare(image) if in_two else image

        with ThreadPoolExecutor(1) as helper:
            coming = helper.submit(ready, missing[0]) if missing else None
            for number, name in enumerate(missing):
                photo = coming.result()
                coming = helper.submit(ready, missing[number + 1]) if number + 1 < len(missing) else None
                shares[name] = self.segmenter.share(photo) if in_two else self.segmenter(photo)
                store.write_json(folder / f"{name}.json", shares[name])
        return np.array([shares[name] for name in cam.names])
