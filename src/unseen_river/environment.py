"""What the final test runs with besides this project's own files: versions and pretrained model files."""

import importlib.metadata
import platform
import subprocess
from pathlib import Path

import rapidocr
import torch
from huggingface_hub.constants import HF_HUB_CACHE

from unseen_river import baselines, lock, small_layer


def driver() -> str:
    """The graphics card's driver version, asked without taking any of its memory."""
    found = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, check=True)
    return found.stdout.split()[0]


def versions() -> dict:
    """Python, every installed package, the CUDA that torch was built for, and the driver."""
    packages = {found.name: found.version for found in importlib.metadata.distributions()}
    return dict(python=platform.python_version(), packages=packages, cuda=torch.version.cuda, driver=driver())


def differences(before: dict, now: dict) -> list[str]:
    """What versions() gave then and gives now, wherever the two differ."""
    absent = "not there"
    different = []
    for old, new in ((before, now), (before["packages"], now["packages"])):
        different += [f"{name} was {old.get(name, absent)} and is {new.get(name, absent)}"
                      for name in sorted((old.keys() | new.keys()) - {"packages"}) if old.get(name) != new.get(name)]
    return different


def model_files() -> dict[str, str]:
    """The checksum of every file of the pinned pretrained models and of the text detector's package.

    Raises FileNotFoundError if a model's weights are not on this computer.
    """
    found = {}
    for name, revision in (*small_layer.BACKBONES.values(), (baselines.WATER_MODEL, baselines.WATER_REVISION)):
        folder = Path(HF_HUB_CACHE) / f"models--{name.replace('/', '--')}" / "snapshots" / revision
        if not (folder / "model.safetensors").exists():
            raise FileNotFoundError(f"the weights of {name} are not in {folder}")
        found |= {f"{name}/{revision}/{path.relative_to(folder).as_posix()}": lock.checksum(path)
                  for path in sorted(folder.rglob("*")) if path.is_file()}
    package = Path(rapidocr.__file__).parent
    return found | {f"rapidocr/{path.relative_to(package).as_posix()}": lock.checksum(path)
                    for path in sorted(package.rglob("*.onnx"))}
