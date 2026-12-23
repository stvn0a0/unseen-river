"""What the final test runs with: versions and model files. No model is loaded."""

import hashlib
import platform
from types import SimpleNamespace

import pytest
import torch

from unseen_river import baselines, environment, small_layer


def test_versions_name_python_every_package_cuda_and_the_driver(monkeypatch):
    monkeypatch.setattr(environment.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="621.47\n"))
    found = environment.versions()
    assert found["python"] == platform.python_version() and found["cuda"] == torch.version.cuda
    assert found["driver"] == "621.47"
    assert {"torch", "transformers", "numpy", "rapidocr"} <= set(found["packages"])


def test_what_differs_is_named_with_both_versions():
    before = dict(python="3.14.0", cuda="13.0", driver="1", packages=dict(torch="1", numpy="2", old="3"))
    now = dict(python="3.14.1", cuda="13.0", driver="1", packages=dict(torch="1", numpy="2.1", new="4"))
    assert environment.differences(before, now) == [
        "python was 3.14.0 and is 3.14.1", "new was not there and is 4", "numpy was 2 and is 2.1",
        "old was 3 and is not there"]
    assert environment.differences(before, before) == []


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.setattr(environment, "HF_HUB_CACHE", str(tmp_path))
    pinned = [*small_layer.BACKBONES.values(), (baselines.WATER_MODEL, baselines.WATER_REVISION)]
    for name, revision in pinned:
        folder = tmp_path / f"models--{name.replace('/', '--')}" / "snapshots" / revision
        folder.mkdir(parents=True)
        (folder / "model.safetensors").write_bytes(name.encode())
    return tmp_path


def test_every_file_of_the_pinned_models_and_of_the_text_detector_is_hashed(hub):
    found = environment.model_files()
    name = f"{baselines.WATER_MODEL}/{baselines.WATER_REVISION}/model.safetensors"
    assert found[name] == hashlib.sha256(baselines.WATER_MODEL.encode()).hexdigest()
    assert sum(name.endswith(".safetensors") for name in found) == 3
    assert any(name.startswith("rapidocr/") and "det" in name for name in found)


def test_a_model_that_is_not_there_is_named(hub):
    next(hub.rglob("models--microsoft*/snapshots/*/model.safetensors")).unlink()
    with pytest.raises(FileNotFoundError, match="beit"):
        environment.model_files()
