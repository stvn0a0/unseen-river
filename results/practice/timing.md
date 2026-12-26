# How long fine-tuning takes

Measured on NVIDIA GeForce RTX 4080 SUPER with real photos from training cameras.
Reading and preparing the photos is included. Other programs were running too. Written by `scripts/time_finetuning.py`.

| Model | Photo size | Blocks trained | Pairs per step | Steps timed | Seconds per step | Peak memory, GB | Minutes per epoch* | Scoring, ms per photo |
|---|---|---|---|---|---|---|---|---|
| siglip2 | 224 | 4 | 10 | 202 | 0.052 | 1.6 | 4 | 3 |
| siglip2 | 448 | 4 | 10 | 202 | 0.108 | 3.1 | 8 | 10 |
| dinov2 | 224 | 4 | 10 | 42 | 0.054 | 1.6 | 4 | 3 |
| dinov2 | 448 | 4 | 10 | 42 | 0.148 | 3.8 | 11 | 13 |
| siglip2 | 224 | 12 | 10 | 42 | 0.068 | 3.3 | 4 | 3 |
| siglip2 | 448 | 12 | 10 | 42 | 0.196 | 7.5 | 13 | 10 |
| siglip2 | 512 | 12 | 10 | 42 | 0.251 | 9.1 | 17 | 13 |
| dinov2 | 448 | 12 | 10 | 42 | 0.274 | 9.9 | 18 | 13 |
| dinov2 | 504 | 12 | 8 | 40 | 0.289 | 9.9 | 24 | 17 |

\* With 324 training cameras and 100 pairs per camera, plus scoring the practice
cameras once (14,000 photos).

Peak memory is what PyTorch held; CUDA itself takes about half a gigabyte more.

## All of Task 11

12 configurations and 2 more seeds of the winner, with 6 epochs in a plain one, take **at most about
24 GPU hours**. That takes the slowest choice at every turn: the larger photos, every block trained
and twice the epochs win. The limit is 60 hours. No cut is needed.
