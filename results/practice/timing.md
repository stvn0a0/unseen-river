# How long fine-tuning takes

Measured on NVIDIA GeForce RTX 4080 SUPER with **made-up photos** (noise, 1280x720 JPEGs), because the real ones weren't available yet.
It will be repeated on real training photos before the full run.
Reading and preparing the photos is included, but they were read over and over, so mostly
from memory and not from the disk. Other programs were running too. Written by `scripts/time_finetuning.py`.

| Model | Photo size | Blocks trained | Pairs per step | Steps timed | Seconds per step | Peak memory, GB | Minutes per epoch* | Scoring, ms per photo |
|---|---|---|---|---|---|---|---|---|
| siglip2 | 224 | 4 | 10 | 202 | 0.062 | 1.6 | 3 | 4 |
| siglip2 | 448 | 4 | 10 | 202 | 0.141 | 3.1 | 9 | 13 |
| dinov2 | 224 | 4 | 10 | 42 | 0.060 | 1.6 | 3 | 5 |
| dinov2 | 448 | 4 | 10 | 42 | 0.189 | 3.8 | 11 | 17 |
| siglip2 | 224 | 12 | 10 | 42 | 0.081 | 3.3 | 4 | 4 |
| siglip2 | 448 | 12 | 10 | 42 | 0.248 | 7.5 | 13 | 13 |
| siglip2 | 512 | 12 | 10 | 42 | 0.320 | 9.1 | 16 | 17 |
| dinov2 | 448 | 12 | 10 | 42 | 0.346 | 9.9 | 17 | 17 |
| dinov2 | 504 | 12 | 8 | 40 | 0.367 | 9.9 | 23 | 22 |

\* With 230 training cameras and 100 pairs per camera, plus scoring the practice
cameras once (14,000 photos).

Peak memory is what PyTorch held; CUDA itself takes about half a gigabyte more.

## All of Task 11

12 configurations and 2 more seeds of the winner, with 6 epochs in a plain one, take **at most about
22 GPU hours**. That takes the slowest choice at every turn: the larger photos, every block trained
and twice the epochs win. The limit is 60 hours. No cut is needed.
