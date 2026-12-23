# Unseen River

One model looks at two photos from a river camera it has never seen and says which shows higher water. Work in progress.

## Install

Python 3.14. Install the CUDA build of PyTorch first, then the package:

```sh
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv/Scripts/python -m pip install -e ".[dev]"
```

## Test

```sh
.venv/Scripts/python -m pytest
```
