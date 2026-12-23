"""Fine-tuning, on made-up cameras and a tiny stand-in for the vision model."""

import dataclasses
import itertools
import json
import math
from collections import Counter
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from unseen_river import finetune, small_layer, store
from unseen_river.baselines import local_day_of_year
from unseen_river.finetune import Config, FineTuned, PairSampler, RiverRanker, pair_loss, train
from unseen_river.sampling import Sample
from unseen_river.score import close_date_mask, rank_agreement

START = datetime(2025, 6, 15, 18)
CONFIG = Config(backbone="siglip2", size=224, lr=1e-3, trainable_blocks=1, epochs=2, augment=True, seed=1)


def camera(cam_id, levels, days=None, extra_levels=(), extra_days=None, lon=-90.0):
    """A camera with a photo on each of the days after START; by default they are 3 days apart."""
    days = np.arange(len(levels)) * 3 if days is None else days
    extra_days = np.arange(len(extra_levels)) * 3 if extra_days is None else extra_days
    return store.CameraRecord(
        cam_id=cam_id, site=f"s-{cam_id}", huc4="0101", lat=40.0, lon=lon, state="NY", tidal=False,
        times=np.array([START + timedelta(days=int(day)) for day in days], dtype="datetime64[s]"),
        names=[f"{cam_id}-{n}.jpg" for n in range(len(levels))],
        levels=np.asarray(levels, dtype=float),
        extra=[Sample(START + timedelta(days=int(day)), f"{cam_id}-x{n}.jpg", float(level))
               for n, (day, level) in enumerate(zip(extra_days, extra_levels))])


def photos_of(cam):
    """Days of the year and levels of the camera's photos, extremes last."""
    times = np.concatenate([cam.times, np.array([s.time for s in cam.extra], dtype="datetime64[s]")])
    return local_day_of_year(times, cam.lon), np.concatenate([cam.levels, [s.level for s in cam.extra]])


# The loss

def test_loss_prefers_right_order():
    a, b, yes = torch.tensor([2.0]), torch.tensor([0.0]), torch.tensor([True])
    assert pair_loss(a, b, yes) < pair_loss(b, a, yes)
    assert pair_loss(b, b, yes).item() == pytest.approx(math.log(2))
    assert pair_loss(a, b, yes) == pair_loss(b, a, ~yes)


def test_loss_is_the_average_over_the_pairs():
    a, b = torch.tensor([2.0, 1.0]), torch.tensor([0.0, 1.5])
    expected = (math.log(1 + math.exp(-2.0)) + math.log(1 + math.exp(-0.5))) / 2
    assert pair_loss(a, b, torch.tensor([True, False])).item() == pytest.approx(expected)


def test_loss_of_a_badly_wrong_pair_is_large_but_finite():
    a = torch.tensor([-1000.0], requires_grad=True)
    loss = pair_loss(a, torch.tensor([0.0]), torch.tensor([True]))
    loss.backward()
    assert loss.item() == pytest.approx(1000.0)
    assert a.grad.item() == pytest.approx(-1.0)


# The pairs

def varied_cameras():
    """Twelve cameras: ten ordinary ones of very different sizes, one with only close dates, one with none."""
    rng = np.random.default_rng(0)
    cams = [camera(f"c{n:02}", rng.gamma(1.0, 3.0, size), rng.integers(0, 540, size),
                   rng.uniform(15, 20, n), rng.integers(0, 540, n), lon=-70.0 - 5 * n)
            for n, size in enumerate([30, 40, 50, 60, 80, 100, 120, 150, 200, 300])]
    return cams + [camera("near", rng.uniform(0, 5, 25), np.arange(25)),
                   camera("sparse", rng.uniform(0, 5, 8), np.arange(8) * 40)]


def test_ten_thousand_pairs_keep_the_rules():
    cams = varied_cameras()
    found = {cam.cam_id: photos_of(cam) for cam in cams}
    pairs = list(itertools.islice(PairSampler(cams, seed=3), 10_000))
    close = 0
    for cam_id, i, j, i_is_higher in pairs:
        days, levels = found[cam_id]
        assert abs(levels[i] - levels[j]) >= 0.05 * np.ptp(levels) > 0
        assert i_is_higher == (levels[i] > levels[j])
        close += close_date_mask(days[[i, j]])[0, 1]
    assert 0.48 <= close / len(pairs) <= 0.52
    counts = Counter(cam_id for cam_id, *_ in pairs)
    assert set(counts) == set(found)
    assert all(abs(count / (len(pairs) / len(cams)) - 1) <= 0.2 for count in counts.values())
    assert 0.48 <= np.mean([i_is_higher for *_, i_is_higher in pairs]) <= 0.52


def test_an_epoch_depends_only_on_its_seed_and_number():
    cams = varied_cameras()
    sampler = PairSampler(cams, seed=3)
    third = sampler.epoch(3)
    assert len(third) == finetune.PAIRS_PER_CAMERA * len(cams)
    assert set(Counter(cam_id for cam_id, *_ in third).values()) == {finetune.PAIRS_PER_CAMERA}
    assert PairSampler(cams[::-1], seed=3).epoch(3) == third
    assert sampler.epoch(4) != third
    assert PairSampler(cams, seed=4).epoch(3) != third
    endless = list(itertools.islice(sampler, len(third) + 1))
    assert endless == sampler.epoch(1) + sampler.epoch(2)[:1]


def test_the_level_range_and_the_pairs_include_the_extremes():
    cam = camera("a", np.linspace(0, 1, 20), extra_levels=[100.0, 60.0])
    pairs = PairSampler([cam], seed=0).epoch(1)
    # 5% of the range is 5, so two regular photos are never far enough apart.
    assert all(max(i, j) >= 20 for _, i, j, _ in pairs)
    assert {max(i, j) for _, i, j, _ in pairs} == {20, 21}


def test_a_camera_with_no_usable_pair_is_skipped_with_a_warning():
    good = camera("good", np.arange(30))
    for bad in (camera("flat", [2.0] * 30), camera("single", [2.0]), camera("empty", [])):
        with pytest.warns(UserWarning, match=f"{bad.cam_id}.*no usable pair"):
            pairs = PairSampler([good, bad], seed=0).epoch(1)
        assert {cam_id for cam_id, *_ in pairs} == {"good"}
        with pytest.warns(UserWarning), pytest.raises(ValueError, match="no camera"):
            PairSampler([bad], seed=0)


def test_pairs_that_cannot_be_half_close_date_are_announced():
    near = camera("near", np.arange(20.0), np.arange(20))
    with pytest.warns(UserWarning, match="100% of the pairs are close-date"):
        PairSampler([near], seed=0)


# The model

class TinyBackbone(torch.nn.Module):
    """Laid out like SigLIP2's vision half, with three small blocks."""

    def __init__(self):
        super().__init__()
        self.embeddings = torch.nn.Conv2d(3, 8, 56, stride=56)
        self.encoder = torch.nn.Module()
        self.encoder.layers = torch.nn.ModuleList(torch.nn.Linear(8, 8) for _ in range(3))
        self.post_layernorm = torch.nn.LayerNorm(8)
        self.head = torch.nn.Linear(8, 8)

    def forward(self, pixel_values, interpolate_pos_encoding):
        x = self.embeddings(pixel_values).flatten(2).transpose(1, 2)
        for block in self.encoder.layers:
            x = x + torch.tanh(block(x))
        x = self.post_layernorm(x)
        return SimpleNamespace(last_hidden_state=x, pooler_output=self.head(x.mean(dim=1)))


@pytest.fixture
def loaded(monkeypatch):
    """Puts TinyBackbone in place of the pinned models, and lists what was asked for."""
    asked = []

    def pretrained(backbone, revision, dtype):
        asked.append((backbone, revision, dtype))
        with torch.random.fork_rng():
            torch.manual_seed(0)
            return TinyBackbone().to(dtype), [0.5] * 3, [0.5] * 3

    monkeypatch.setattr(small_layer, "pretrained", pretrained)
    return asked


HEADS = {"backbone.post_layernorm", "backbone.head", "head"}


@pytest.mark.parametrize("blocks, trained", [
    (0, set()), (1, {"backbone.encoder.layers.2"}),
    (3, {f"backbone.encoder.layers.{n}" for n in range(3)}),
])
def test_only_the_last_blocks_the_norm_and_the_heads_are_trained(loaded, blocks, trained):
    model = RiverRanker("siglip2", blocks)
    assert {name.rpartition(".")[0] for name, p in model.named_parameters() if p.requires_grad} == HEADS | trained
    assert loaded == [("siglip2", small_layer.BACKBONES["siglip2"][1], torch.float32)]


def test_more_blocks_than_there_are_is_an_error(loaded):
    with pytest.raises(ValueError, match="3 blocks"):
        RiverRanker("siglip2", 4)


def test_a_photo_gets_one_score_from_the_small_layers_features(loaded):
    model = RiverRanker("siglip2", 1)
    torch.nn.init.normal_(model.head.weight)
    pixels = torch.randn(5, 3, 224, 224)
    scores = model(pixels)
    assert scores.shape == (5,)
    expected = small_layer.photo_features("siglip2", model.backbone, pixels) @ model.head.weight[0]
    torch.testing.assert_close(scores, expected)


@pytest.mark.parametrize("change, message", [
    (dict(backbone="clip"), "backbone"), (dict(size=300), "size"), (dict(size=504), "size"),
    (dict(backbone="dinov2", size=512), "size"), (dict(epochs=0), "epochs"), (dict(lr=0.0), "lr"),
])
def test_a_config_that_cannot_work_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(CONFIG, **change)


def test_the_rate_rises_then_falls_to_nearly_nothing():
    rates = [finetune._rate(step, 200) for step in range(200)]
    top = rates.index(max(rates))
    assert max(rates) == pytest.approx(1.0) and 0 < top < 30
    assert 0 < rates[0] < 0.2 and 0 < rates[-1] < 0.01
    assert rates[:top + 1] == sorted(rates[:top + 1]) and rates[top:] == sorted(rates[top:], reverse=True)


# Training

@pytest.fixture
def project(tmp_path, monkeypatch, loaded):
    """Four training cameras and one each for practice and the final test. A photo's red is its level."""
    monkeypatch.setattr(store, "DATA", tmp_path / "data")
    monkeypatch.setattr(store, "SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(store, "_final_unlocked", False)
    monkeypatch.setattr(finetune, "PAIRS_PER_CAMERA", 12)
    monkeypatch.setattr(finetune, "BATCH_PAIRS", dict.fromkeys(finetune.BATCH_PAIRS, 5))
    ids = ["t0", "t1", "t2", "t3", "pr", "fi"]
    store.write_json(store.SPLIT, dict(train=ids[:4], practice=["pr"], final=["fi"], dropped=[]))
    rng = np.random.default_rng(0)
    cams = {}
    for cam_id in ids:
        extra = [0.0, 1.0] if cam_id in ids[:4] else []
        cam = cams[cam_id] = camera(cam_id, rng.uniform(0, 1, 16), np.arange(16) * 12, extra)
        for name, level in zip(cam.names + [s.name for s in cam.extra], [*cam.levels, *extra]):
            path = store.photo_path(cam_id, name, masked=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            pixels = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
            pixels[..., 0] = level * 250
            Image.fromarray(pixels).save(path, "JPEG", quality=95)
    return SimpleNamespace(cams=cams, train=[cams[cam_id] for cam_id in ids[:4]], out=tmp_path / "runs")


def weights(run):
    [path] = run.glob("*.safetensors")
    return load_file(path)


def assert_same(a, b):
    assert a.keys() == b.keys()
    assert all(torch.equal(a[name], b[name]) for name in a)


class Killed(BaseException):
    pass


@pytest.mark.parametrize("when", ["in epoch 2", "while saving epoch 2"])
def test_a_killed_run_goes_on_to_the_same_weights(project, monkeypatch, when):
    whole = train(CONFIG, project.train, project.out / "whole", device="cpu")

    with monkeypatch.context() as patch:
        if when == "in epoch 2":
            epoch = PairSampler.epoch
            patch.setattr(PairSampler, "epoch", lambda self, n: epoch(self, n) if n == 1 else (_ for _ in ()).throw(Killed))
        else:
            write_json, calls = store.write_json, itertools.count(1)

            def write(path, value):
                if next(calls) == 2:
                    raise Killed
                write_json(path, value)

            patch.setattr(store, "write_json", write)
        with pytest.raises(Killed):
            train(CONFIG, project.train, project.out / "killed", device="cpu")
    assert json.loads((project.out / "killed" / "run.json").read_bytes())["epoch"] == 1

    resumed = train(CONFIG, project.train[::-1], project.out / "killed", device="cpu")
    assert_same(weights(resumed), weights(whole))
    assert sorted(path.name for path in resumed.iterdir()) == sorted(path.name for path in whole.iterdir())


def test_frozen_weights_stay_and_the_others_move(project, loaded):
    after = weights(train(CONFIG, project.train, project.out, device="cpu"))
    before = RiverRanker("siglip2", 1).state_dict()
    moved = {name.rpartition(".")[0] for name in before if not torch.equal(before[name], after[name])}
    assert moved == HEADS | {"backbone.encoder.layers.2"}
    assert {tensor.dtype for tensor in after.values()} == {torch.float32}


def test_a_finished_run_is_not_repeated(project, monkeypatch):
    out = train(CONFIG, project.train, project.out, device="cpu")
    before = {path.name: path.stat().st_mtime_ns for path in out.iterdir()}
    monkeypatch.setattr(finetune, "RiverRanker", lambda *args: pytest.fail("loaded a model"))
    assert train(CONFIG, project.train, project.out, device="cpu") == out
    assert {path.name: path.stat().st_mtime_ns for path in out.iterdir()} == before


def test_going_on_with_anything_else_is_an_error(project, monkeypatch):
    train(CONFIG, project.train, project.out, device="cpu")
    with pytest.raises(ValueError, match="config: move that folder aside and run again"):
        train(dataclasses.replace(CONFIG, epochs=3), project.train, project.out, device="cpu")
    with pytest.raises(ValueError, match="cameras"):
        train(CONFIG, project.train[:3], project.out, device="cpu")
    other = dataclasses.replace(project.train[0], levels=project.train[0].levels + 1)
    with pytest.raises(ValueError, match="cameras"):
        train(CONFIG, [other, *project.train[1:]], project.out, device="cpu")
    monkeypatch.setattr(finetune, "PAIRS_PER_CAMERA", 14)
    with pytest.raises(ValueError, match="pairs_per_camera"):
        train(CONFIG, project.train, project.out, device="cpu")


@pytest.mark.parametrize("cam_id", ["pr", "fi"])
def test_only_training_cameras_are_trained_on(project, cam_id):
    with pytest.raises(ValueError, match=f"{cam_id} is not a training camera"):
        train(CONFIG, [*project.train, project.cams[cam_id]], project.out, device="cpu")
    assert not project.out.exists()


def test_running_out_of_memory_says_what_to_do(project, monkeypatch):
    def full(*args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(finetune, "pair_loss", full)
    with pytest.raises(RuntimeError, match="5 pairs at size 224.*BATCH_PAIRS.*move .* aside.*run again"):
        train(CONFIG, project.train, project.out, device="cpu")


def test_a_loss_that_is_not_a_number_stops_the_run(project, monkeypatch):
    monkeypatch.setattr(finetune, "pair_loss", lambda a, b, higher: (a - b).sum() * float("nan"))
    with pytest.raises(RuntimeError, match="loss"):
        train(CONFIG, project.train, project.out, device="cpu")
    assert not (project.out / "run.json").exists()


# Augmentation

def pair_pixels(project, augment):
    """What the model is shown for one photo paired with itself, over 20 pairs."""
    config = dataclasses.replace(CONFIG, augment=augment)
    pairs = [("t0", 0, 0, True)] * 20
    batches = finetune._batches(config, project.train, pairs, 1, [0.5] * 3, [0.5] * 3)
    shown = np.concatenate([np.stack([first, second], axis=1) for first, second, _ in batches])
    return shown, small_layer.photo_pixels(
        [store.open_photo("t0", "t0-0.jpg", masked=True)], 224, [0.5] * 3, [0.5] * 3)[0]


def test_without_augmentation_the_whole_photo_is_shown_as_it_is(project):
    shown, plain = pair_pixels(project, augment=False)
    assert shown.shape == (20, 2, 3, 224, 224)
    assert (shown == plain).all()


def test_both_photos_of_a_pair_get_the_same_crop_but_their_own_light(project, monkeypatch):
    shown, plain = pair_pixels(project, augment=True)
    assert not any((first == second).all() for first, second in shown)
    monkeypatch.setattr(finetune, "BRIGHTNESS", 0.0)
    monkeypatch.setattr(finetune, "COLOR", 0.0)
    shown, plain = pair_pixels(project, augment=True)
    assert (shown[:, 0] == shown[:, 1]).all()
    assert len({pair.tobytes() for pair in shown}) == 20  # every pair has its own crop
    assert sum((first == plain).all() for first, _ in shown) <= 2  # a crop can round to the whole photo


def test_without_color_changes_the_crops_stay(project):
    config = dataclasses.replace(CONFIG, color=False)
    pairs = [("t0", 0, 0, True)] * 20
    batches = finetune._batches(config, project.train, pairs, 1, [0.5] * 3, [0.5] * 3)
    shown = np.concatenate([np.stack([first, second], axis=1) for first, second, _ in batches])
    assert (shown[:, 0] == shown[:, 1]).all()  # no light of their own
    assert len({pair.tobytes() for pair in shown}) == 20  # but still a crop of their own
    with_color, _ = pair_pixels(project, augment=True)
    assert not (shown == with_color).all()


def test_the_crops_are_the_same_with_and_without_color_changes(project, monkeypatch):
    pairs = [("t0", 0, 0, True)] * 5
    crops = []
    prepare = finetune._prepare

    def seen(cam_id, name, size, mean, std, crop=None, gains=None):
        crops.append(crop)
        return prepare(cam_id, name, size, mean, std, crop, gains)

    monkeypatch.setattr(finetune, "_prepare", seen)
    monkeypatch.setattr(finetune, "LOADERS", 1)
    for color in (True, False):
        list(finetune._batches(dataclasses.replace(CONFIG, color=color), project.train, pairs, 1, [0.5] * 3, [0.5] * 3))
    assert crops[:10] == crops[10:]


def test_the_color_switch_is_saved_and_checked_when_a_run_goes_on(project):
    config = dataclasses.replace(CONFIG, color=False)
    out = train(config, project.train, project.out, device="cpu")
    assert json.loads((out / "run.json").read_bytes())["config"]["color"] is False
    assert FineTuned(out, device="cpu").config == config
    with pytest.raises(ValueError, match="config"):
        train(CONFIG, project.train, project.out, device="cpu")


# Using it

def test_a_trained_model_reads_an_unseen_camera(project):
    config = dataclasses.replace(CONFIG, epochs=10, augment=False)
    method = FineTuned(train(config, project.train, project.out, device="cpu"), device="cpu")
    cam = project.cams["pr"]
    predicted = method.predict(cam)
    assert predicted.shape == cam.levels.shape and predicted.dtype == np.float64
    assert rank_agreement(predicted, cam.levels) > 0.8


def test_a_checkpoint_brings_its_own_config_and_revision(project, monkeypatch, loaded):
    out = train(CONFIG, project.train, project.out, device="cpu")
    pinned = small_layer.BACKBONES["siglip2"]
    monkeypatch.setitem(small_layer.BACKBONES, "siglip2", (pinned[0], "newer"))
    loaded.clear()
    method = FineTuned(out, device="cpu")
    assert method.config == CONFIG
    assert loaded == [("siglip2", pinned[1], torch.float32)]


def test_the_final_test_stays_locked(project):
    method = FineTuned(train(CONFIG, project.train, project.out, device="cpu"), device="cpu")
    with pytest.raises(store.FinalTestLocked):
        method.predict(project.cams["fi"])
    with pytest.raises(ValueError, match="camera empty has no photos"):
        method.predict(camera("empty", []))


def test_an_unfinished_run_is_not_used(project, monkeypatch):
    out = train(CONFIG, project.train, project.out, device="cpu")
    saved = json.loads((out / "run.json").read_bytes())
    store.write_json(out / "run.json", saved | dict(epoch=1))
    with pytest.raises(ValueError, match="1 of 2 epochs"):
        FineTuned(out, device="cpu")


# The card

def test_the_card_is_capped_at_eleven_and_a_half_gigabytes(monkeypatch):
    seen = []
    monkeypatch.setattr(finetune, "check_card", lambda: seen.append("checked"))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(total_memory=16 * 1024**3))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", seen.append)
    finetune._use_card()
    assert seen == ["checked", pytest.approx(11.5 / 16)]


def test_training_and_scoring_on_the_card_both_cap_it(project, monkeypatch):
    out = train(CONFIG, project.train, project.out / "done", device="cpu")

    def capped():
        raise Killed  # before anything can reach a real card

    monkeypatch.setattr(finetune, "_use_card", capped)
    with pytest.raises(Killed):
        FineTuned(out)
    with pytest.raises(Killed):
        train(CONFIG, project.train, project.out / "new")


def test_a_finished_run_can_be_shown_the_original_photos(project):
    out = train(CONFIG, project.train, project.out, device="cpu")
    model = FineTuned(out, device="cpu")
    cam = project.train[0]
    for n, name in enumerate(cam.names):
        path = store.photo_path(cam.cam_id, name, masked=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The covered photos in the opposite order, so the scores must come out reversed.
        other = cam.names[-1 - n]
        path.write_bytes(store.photo_path(cam.cam_id, other, masked=True).read_bytes())
    np.testing.assert_allclose(model.predict(cam, masked=False), model.predict(cam)[::-1])
    np.testing.assert_array_equal(model.predict(cam, masked=True), model.predict(cam))
