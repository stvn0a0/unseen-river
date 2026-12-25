# Practice decision

70 practice cameras. Each score is the median over cameras with its 95% range from resampling river basins.
"Right of 100" is how many of 100 pairs the median stands for.

## All methods

| Method | All pairs | Right of 100 | Cameras | Close-date pairs | Right of 100 | Cameras |
|---|---|---|---|---|---|---|
| season | +0.226 [+0.148, +0.351] | 61 | 70 | +0.050 [+0.030, +0.113] | 53 | 70 |
| season_near | +0.267 [+0.214, +0.347] | 63 | 70 | +0.092 [+0.076, +0.125] | 55 | 70 |
| brightness | +0.083 [+0.029, +0.137] | 54 | 70 | +0.034 [+0.009, +0.071] | 52 | 70 |
| water | +0.217 [+0.163, +0.258] | 61 | 70 | +0.190 [+0.120, +0.228] | 60 | 70 |
| small_layer | +0.474 [+0.372, +0.559] | 74 | 70 | +0.375 [+0.291, +0.468] | 69 | 70 |
| fine-tuned | +0.554 [+0.474, +0.574] | 78 | 70 | +0.509 [+0.406, +0.542] | 75 | 70 |

"fine-tuned" is the winning setup, configuration 4: dinov2 at 448, learning rate 1e-05, 4 blocks trained,
6 epochs, all augmentation. Its score on each camera is the average over seeds 1, 2 and 3.
The run that would ship is seed 1, in `data/runs/tune/dinov2-448-lr1e-05-blocks4-epochs6-seed1`.
All 12 configurations are in `configs.csv`.

## Gains

A gain is the median over cameras of the first method's score minus the second's.

| Gain | All pairs | Close-date pairs |
|---|---|---|
| small_layer over season | +0.254 [+0.038, +0.385] | +0.325 [+0.190, +0.448] |
| small_layer over season_near | +0.223 [+0.054, +0.335] | +0.288 [+0.177, +0.428] |
| small_layer over brightness | +0.376 [+0.338, +0.441] | +0.351 [+0.231, +0.395] |
| small_layer over water | +0.250 [+0.164, +0.289] | +0.190 [+0.104, +0.226] |
| fine-tuned over season | +0.303 [+0.162, +0.440] | +0.452 [+0.333, +0.534] |
| fine-tuned over season_near | +0.268 [+0.162, +0.359] | +0.415 [+0.345, +0.506] |
| fine-tuned over brightness | +0.477 [+0.380, +0.508] | +0.453 [+0.389, +0.497] |
| fine-tuned over water | +0.314 [+0.216, +0.336] | +0.289 [+0.220, +0.317] |
| fine-tuned over small_layer | +0.065 [+0.036, +0.137] | +0.092 [+0.055, +0.157] |

## Does the extra training earn its place?

**Fine-tuned model ships.** On close-date pairs its gain over the small layer is +0.092 [+0.055, +0.157].
The whole range is above 0.

What happens next: it is the model. The one that ships is the seed 1 run. The small layer goes through the
final test too, and both results are published.

## Go or stop

**GO.** Judged on the fine-tuned model, the model that would ship. Its all-pairs median is +0.554
(Go needs at least 0.35). Its close-date gain over season is +0.452 [+0.333, +0.534] and over season_near
+0.415 [+0.345, +0.506] (Go needs both medians at least 0.10 with the whole range above 0; a range that
includes 0 or lies below it means Stop).

What happens next: continue to the shortcut checks, "cannot tell" and the one-time final test.

## A limit

The fine-tuned setup was the best of 12 on these same cameras, so its practice score is a little flattering. The final test isn't.
