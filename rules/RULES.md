# The test rules

These rules decide pass or fail. They are fixed and locked by checksum before
any model training.

## Words used here

**Score.** For each camera, how well a method's order of the photos matches the
gauge's order (Kendall rank agreement: 0 is guessing, 1 is perfect). Pairs with
equal gauge readings are left out, and a tied prediction earns nothing. A camera
with fewer than 10 pairs with different readings has no score and is left out.
The score of a method is the median over cameras. A score of t stands for
(1 + t) / 2 of pairs in the right order.

**All pairs** means every pair of photos from one camera.

**Close-date pairs** are pairs whose days of the year are at most 30 apart,
wrapping at New Year, whatever the years. The calendar barely helps on these, so
the headline number is on close-date pairs. All pairs are reported next to it.

**95% range.** Made by resampling whole river basins (USGS 4-digit codes, HUC4).
Each of 10,000 draws picks as many basins as there are, with replacement, and
takes all their cameras; the range runs from the 2.5th to the 97.5th percentile
of the draws' medians. The random seed is 0.

**Gain.** For each camera, one method's score minus another's. The gain is the
median of these per-camera differences, with its 95% range. It is not the
difference between the two methods' medians.

**Time-of-year guess** means both season methods, 1 and 2 below. A model has to
beat each of them.

## Which basins can be in the final test

Only basins nobody has looked at. A basin with a pilot camera
(`rules/pilot_sites.json`) or a site in `rules/seen_sites.json` goes to training
or practice. The seen sites are two cameras whose photos were viewed while
building the caption cover.

## Simple methods

1. Time of year only.
2. Time of year, weighted toward nearby training cameras.
3. Brightness and color.
4. Amount of water in the picture, from an off-the-shelf, openly licensed
   segmentation model.
5. The small trained layer: the vision model kept fixed, with only the last step
   trained.

For reference, not as a rival: the small layer trained on 32 labeled photos from
the same camera. It shows what a camera's own history is worth.

## First milestone: practice cameras

**Best model.** The 12 fine-tuning configurations (see below) are ranked by their
close-date median on practice cameras. The winning setup is then judged on its
three-run average, taken camera by camera. The go or stop rule below is applied
to the model that would ship: the fine-tuned model or the small layer, as decided
under "Does the extra training earn its place?".

| Outcome | Rule | What happens |
|---|---|---|
| Go | On close-date pairs, the best model beats the time-of-year guess by a median of at least 0.10, with the whole range above 0, and its all-pairs median is at least 0.35 | Continue |
| Stop | The range for that gain includes 0 or lies below it | Stop and decide before any more work |
| In between | Anything else | Stop and decide before any more work, with a recommendation |

The gain is taken over each season method separately. Go needs both to pass.
Stop applies if either range includes 0 or lies below it.

## Does the extra training earn its place?

| Outcome | Rule, on close-date pairs from practice cameras | What happens |
|---|---|---|
| Fine-tuned model ships | It beats the small layer, with the whole range of the median gain above 0 | It is the model |
| Small layer ships | Anything else | It is the model, and the page says the extra training didn't help |

The comparison uses the average of the fine-tuned model's three training runs:
each camera's score is the average of its scores in the three runs. The three
runs use random seeds 1, 2 and 3. The fine-tuned model that ships is the one from
seed 1, named here in advance, not the best of the three. Both the fine-tuned
model and the small layer go through the final test, and both results are
published.

Fine-tuning gets a fixed budget of 12 practice configurations, including the
choice of vision model and photo size. Only the winning setup gets three runs.

## The final test, read once

All three endings are published.

| Ending | Rule | What the page leads with |
|---|---|---|
| Strong | All-pairs median at least 0.45, and on close-date pairs the model beats simple methods 1 to 4, each with the whole range above 0 | "It can, more often than not" |
| Modest | It beats the time-of-year guess on close-date pairs with the whole range above 0, but misses "Strong" | "A little, and here's where" |
| Weak | Anything else | "Not yet, and here's what fooled it" |

If brightness or water amount does as well as the model, the first line of the
results says so. "Does as well as the model" means that the model's close-date
gain over that method does not have its whole range above 0.

A bug in the code can also stop the final run before there is a result. Then I
make the smallest fix, commit a note with the reason (`rules/fixes.json`), and
repeat the rehearsal and the freeze. The steps that were finished are kept, and
the run goes on. No setting, model, photo or rule may change. The result names
both versions of the code and the reason.

A bug found after the final test can be fixed, but both the old and the new
numbers are then published, with the reason.

## Changes

If time runs short, I cut fine-tuning configurations, never the test rules.

Once the scoring code is locked, I change it only if every number stays
identical.
