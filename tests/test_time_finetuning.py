"""The timing script, with training and the graphics card stood in for."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from unseen_river import finetune, store

SPEC = importlib.util.spec_from_file_location("timing", Path(__file__).parents[1] / "scripts" / "time_finetuning.py")
timing = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(timing)

LINE = dict(backbone="siglip2", size=224, blocks=4, batch=10, steps=200, step=0.1, peak=1.6, score=0.004)


@pytest.mark.parametrize("real", [True, False])
def test_only_made_up_photos_are_said_to_have_come_from_memory(monkeypatch, real):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda number: "a card")
    text = timing.report([LINE], 10, 100, real)
    assert ("from memory" in text) is not real
    assert ("read over and over" in text) is not real
    assert "Other programs were running too." in text


def test_steps_are_counted_with_the_cameras_that_give_pairs(tmp_path, monkeypatch):
    class Sampler:
        """Three of the four cameras have a usable pair."""

        def __init__(self, cams, seed):
            pass

        def __len__(self):
            return 3 * finetune.PAIRS_PER_CAMERA

    class Method:
        def __init__(self, out):
            pass

        def predict(self, cam):
            return [0.0]

    monkeypatch.setattr(timing, "RUNS", [("siglip2", 224, 4, 6)])
    monkeypatch.setattr(finetune, "PAIRS_PER_CAMERA", 100)
    monkeypatch.setattr(finetune, "PairSampler", Sampler)
    ran = []  # steps in each training run

    def train(config, cams, out):
        ran.append(len(Sampler(cams, config.seed)) // 10)
        return out

    monkeypatch.setattr(finetune, "train", train)
    monkeypatch.setattr(finetune, "FineTuned", Method)
    monkeypatch.setattr(store, "read_json", lambda path, default: dict(history=[dict(seconds=12.0)]))
    for name in ("empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 1024**3)
    [line] = timing.measure([SimpleNamespace()] * 4, tmp_path)
    assert ran == [line["steps"]] == [6]  # 3 cameras x 20 pairs, in batches of 10
    assert line["step"] == 2.0
