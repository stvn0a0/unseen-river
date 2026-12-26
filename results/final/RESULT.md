# It can, more often than not

The model puts 74 of 100 close-date pairs in the right order. The two time-of-year methods get 54 and 56. On all pairs it is 78, against 61 and 63.

105 cameras in 44 river basins were tested, with 20999 photos. 105 of them have a close-date score, in 44 basins, and 105 an all-pairs score. 0 have no usable photo.

1 photo was left out as bad before the run, and 0 became unreadable during it. `result.json` lists them.

The model is the fine-tuned model. A score is the rank agreement with the gauge (0 is guessing, 1 is
perfect), as the median over cameras, with its 95% range from resampling whole river basins. "Right of 100" is
how many of 100 pairs of photos that stands for. Close-date pairs are at most 30 days of the year apart, where the
calendar barely helps.

## The rules and the ending

| Check | Found | Met |
|---|---|---|
| All-pairs median at least 0.45 | +0.561 | yes |
| Close-date gain over time of year only: whole range above 0 | +0.372 [+0.309, +0.452] | yes |
| Close-date gain over time of year, nearby cameras weighing more: whole range above 0 | +0.353 [+0.283, +0.426] | yes |
| Close-date gain over brightness and color: whole range above 0 | +0.439 [+0.393, +0.513] | yes |
| Close-date gain over amount of water in the picture: whole range above 0 | +0.232 [+0.165, +0.301] | yes |

| Ending | Rule | What it leads with | Reached |
|---|---|---|---|
| Strong | All-pairs median at least 0.45, and on close-date pairs the model beats simple methods 1 to 4, each with the whole range above 0 | "It can, more often than not" | **this one** |
| Modest | It beats the time-of-year guess on close-date pairs with the whole range above 0, but misses Strong | "A little, and here's where" | no |
| Weak | Anything else | "Not yet, and here's what fooled it" | no |

All three endings would have been published.

## All methods

| Method | All pairs | Right of 100 | Cameras | Close-date pairs | Right of 100 | Cameras |
|---|---|---|---|---|---|---|
| 1. Time of year only | +0.220 [+0.107, +0.350] | 61 [55, 67] | 105 | +0.070 [+0.037, +0.135] | 54 [52, 57] | 105 |
| 2. Time of year, nearby cameras weighing more | +0.258 [+0.116, +0.391] | 63 [56, 70] | 105 | +0.119 [+0.041, +0.163] | 56 [52, 58] | 105 |
| 3. Brightness and color | -0.021 [-0.058, +0.033] | 49 [47, 52] | 105 | +0.004 [-0.018, +0.046] | 50 [49, 52] | 105 |
| 4. Amount of water in the picture | +0.254 [+0.177, +0.321] | 63 [59, 66] | 105 | +0.189 [+0.141, +0.277] | 59 [57, 64] | 105 |
| 5. Small trained layer | +0.412 [+0.348, +0.525] | 71 [67, 76] | 105 | +0.359 [+0.321, +0.438] | 68 [66, 72] | 105 |
| Fine-tuned model | +0.561 [+0.504, +0.596] | 78 [75, 80] | 105 | +0.488 [+0.437, +0.518] | 74 [72, 76] | 105 |

For reference, not a rival: the small layer trained on 32 labeled photos of the same camera. It is
scored on fewer photos, the ones it was not trained on, so its line can't be compared exactly with those above.

| Method | All pairs | Right of 100 | Cameras | Close-date pairs | Right of 100 | Cameras |
|---|---|---|---|---|---|---|
| Trained on the camera itself | +0.549 [+0.521, +0.582] | 77 [76, 79] | 105 | +0.403 [+0.365, +0.446] | 70 [68, 72] | 105 |

## The model's gain over each method

A gain is the median over cameras of the model's score minus the other method's.

| Gain | All pairs | Close-date pairs |
|---|---|---|
| 1. Time of year only | +0.304 [+0.195, +0.386] | +0.372 [+0.309, +0.452] |
| 2. Time of year, nearby cameras weighing more | +0.282 [+0.143, +0.375] | +0.353 [+0.283, +0.426] |
| 3. Brightness and color | +0.554 [+0.449, +0.589] | +0.439 [+0.393, +0.513] |
| 4. Amount of water in the picture | +0.279 [+0.210, +0.318] | +0.232 [+0.165, +0.301] |
| 5. Small trained layer | +0.080 [+0.053, +0.121] | +0.089 [+0.051, +0.104] |

## Fine-tuned model against small trained layer

| Gain | All pairs | Close-date pairs |
|---|---|---|
| Fine-tuned minus small layer | +0.080 [+0.053, +0.121] | +0.089 [+0.051, +0.104] |

The fine-tuned model shipped, because on close-date pairs from the practice cameras it beat the small trained layer by +0.092 [+0.055, +0.157], with the whole range above 0. That gain averages the fine-tuned model's score on each camera over three training runs. The fine-tuned model tested here is the one with random seed 1, named in advance and not picked as the best of the three. This was decided before the final test. Both went through it, and both results are here.

## "Cannot tell"

The model answers a pair only if it is sure enough. How sure was settled on the practice cameras
(`rules/abstain.json`) and used here unchanged. These are pairs close in date with different water levels, and
each camera counts the same.

| Cameras | Pairs answered | Right among those answered | Cameras counted |
|---|---|---|---|
| These | 76 of 100 | 77 of 100 | 105 |
| Practice, where it was settled | 78 of 100 | 80 of 100 | 70 |

## Shortcut checks

These look for signs that the model reads something other than the water. They can't change the ending. A group of
fewer than 5 cameras is marked: its number means little, and so does its range.

## Snow and ice

2269 of 20999 photos are flagged as showing snow or ice (threshold 0).
0 cameras have no close-date score without snowy photos, though with them there is one.
Snow flag checked by eye: 91 of 100 right, which passes.

| Photos | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| all photos | +0.561 [+0.504, +0.596] | 105 | +0.488 [+0.437, +0.518] | 105 |  |
| without snowy photos | +0.589 [+0.542, +0.623] | 105 | +0.502 [+0.482, +0.520] | 105 |  |

## Captions

The model is the same, fitted on painted-over photos. Only what it is shown changes. The two scores should
barely differ.

| Captions | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| painted over | +0.561 [+0.504, +0.596] | 105 | +0.488 [+0.437, +0.518] | 105 |  |
| left in | +0.577 [+0.501, +0.602] | 105 | +0.493 [+0.450, +0.531] | 105 |  |
| left in minus painted over, camera by camera | +0.001 [-0.002, +0.003] | 105 | +0.002 [+0.000, +0.004] | 105 |  |

## Tidal

| Cameras that are | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| tidal | +0.615 [+0.580, +0.651] | 2 | +0.597 [+0.569, +0.624] | 2 | too few cameras to mean much |
| not tidal | +0.550 [+0.492, +0.596] | 103 | +0.487 [+0.432, +0.511] | 103 |  |

## View shift

| Cameras that are | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| moved | +0.419 [+0.220, +0.504] | 11 | +0.305 [+0.212, +0.555] | 11 |  |
| not moved | +0.589 [+0.532, +0.601] | 83 | +0.503 [+0.458, +0.528] | 83 |  |
| couldn't tell | +0.371 [+0.269, +0.644] | 11 | +0.413 [+0.152, +0.517] | 11 |  |

## Level change

| Cameras that are | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| 1 to 2 ft | +0.440 [+0.144, +0.583] | 13 | +0.387 [+0.229, +0.509] | 13 |  |
| over 2 to 5 ft | +0.532 [+0.462, +0.599] | 53 | +0.483 [+0.398, +0.506] | 53 |  |
| over 5 ft | +0.594 [+0.528, +0.639] | 39 | +0.555 [+0.480, +0.587] | 39 |  |

## Region

| Cameras that are | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| Northeast | +0.651 [+0.574, +0.716] | 9 | +0.589 [+0.504, +0.626] | 9 |  |
| Midwest | +0.507 [+0.440, +0.536] | 63 | +0.442 [+0.393, +0.490] | 63 |  |
| South | +0.580 [+0.229, +0.700] | 9 | +0.554 [+0.235, +0.604] | 9 |  |
| West | +0.596 [+0.492, +0.627] | 24 | +0.509 [+0.400, +0.555] | 24 |  |
| other | no score | 0 | no score | 0 | too few cameras to mean much |

A view counts as moved if monthly median photos are shifted by more than 5% of the width for at
least 2 months. "couldn't tell" means too few months, or months too unlike to be matched, so a move
could be hiding there. "not moved" can also hide a move when some months couldn't be compared. Level change is the range of a camera's sampled gauge levels, and an exact 2 or 5 ft
counts in the lower group. Regions are the US Census regions of the camera's state.

## Failure photos

None here yet: failure photos come later, after the game pairs are played. Each camera's scores are in `result.json`.
