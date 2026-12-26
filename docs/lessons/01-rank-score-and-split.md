# Lesson 1: the rank score, and splitting by river basin

Nothing here assumes you have seen any of this before.

## 1. What the model is asked to do

A river camera takes photos of one spot. The model reads each photo and gives it
one number, its score. A bigger number means "I think the water was higher". The
number is not in feet. It only means something next to the score of another photo
from the same camera.

The gauge beside the river measures the real water level. So for each photo we
have two numbers: the model's score and the gauge's level. We want to know one
thing: does the model put the photos in the same order as the gauge?

## 2. The rank score (Kendall rank agreement)

Take every pair of photos from one camera. For each pair ask: does the model pick
the same photo as higher as the gauge does?

- Yes: +1.
- No, it picks the other one: -1.
- The model gives both the same score: 0. It did not answer.
- The gauge reads the same for both: the pair is left out. There is no right
  answer to give.

Add these up and divide by the number of pairs that were not left out:

    score = (right - wrong) / (pairs with different levels)

1 means every pair is right, -1 means every pair is backwards, and 0 is what
guessing gets.

A score of t stands for (1 + t) / 2 of pairs in the right order. So 0.30 means 65
of 100 pairs right.

### Worked example

Five photos from one camera:

| Photo | Day of year | Gauge (ft) | Model's score |
|---|---|---|---|
| P1 | 10 | 2.0 | 0.2 |
| P2 | 25 | 3.5 | 0.5 |
| P3 | 355 | 1.0 | 0.1 |
| P4 | 200 | 5.0 | 0.6 |
| P5 | 215 | 4.0 | 0.9 |

Five photos make 5 x 4 / 2 = 10 pairs. The gauge's order, low to high, is P3, P1,
P2, P5, P4. The model's order is P3, P1, P2, P4, P5. Only one pair is swapped:
the gauge says P4 is higher than P5 (5.0 > 4.0), and the model says the opposite
(0.6 < 0.9).

    score = (9 - 1) / 10 = 0.8

which is (1 + 0.8) / 2 = 0.9, or 9 pairs out of 10.

Only the order matters. Multiply every model score by 100 and nothing changes.

**Too few pairs.** A camera with fewer than 10 pairs with different levels gets
no score at all ("not a number"), and is left out. That is different from 0,
which would claim the model had done no better than guessing. A river whose level
never moved is the plain case.

## 3. Close-date pairs

Rivers have seasons. Many run high in spring and low in late summer. A "model"
that never looks at the water, and only reads the season from the leaves and the
light, would still get many pairs right. That is why one of the methods to beat
is a **time-of-year guess**, which knows only the date.

To make the calendar much less useful, we also score only the pairs whose days of
the year are **at most 30 apart**. Two June photos a week apart look like the
same season, so the model has to look at the water.

The year wraps around. Day 355 and day 10 are not 345 days apart but
365 - 345 = 20. The year each photo was taken does not matter.

### The same example, close-date pairs only

| Pair | Days apart | Close? | Model |
|---|---|---|---|
| P1, P2 | 15 | yes | right |
| P1, P3 | 345, so 20 | yes | right |
| P4, P5 | 15 | yes | wrong |
| P2, P3 | 330, so 35 | no | |

The other six pairs are far apart too. So:

    close-date score = (2 - 1) / 3 = 0.33

On all pairs the model scored 0.8. On close-date pairs it scores 0.33. The easy
pairs were carrying it. (With only 3 pairs, the real code would give this camera
no score. It is small so you can check it by hand.)

## 4. From many cameras to one number, with a range

Score each camera by itself, then take the **median** over cameras: sort the
scores and take the middle one (or the average of the middle two). One strange
camera can't drag a median far.

But we only tested some rivers. Had we happened to pick others, the median would
differ. How much? We can't go and fetch new rivers, so we **resample** the ones we
have: draw from them at random, allowing repeats, and recompute.

The thing we draw is a whole **river basin**, not a camera. A basin is a region
that drains to one river system; USGS numbers them, and we use the first 4 digits
of the number. Cameras in one basin see the same storms and similar land, so they
tend to succeed or fail together. Four cameras in one basin are not four separate
pieces of evidence.

### Worked example

Three basins: A has cameras scoring 0.5 and 0.4, B has one scoring 0.1, C has one
scoring 0.3. The median of 0.5, 0.4, 0.1, 0.3 is 0.35.

Each draw picks 3 basins, with repeats allowed, and takes all their cameras:

| Draw | Cameras' scores, sorted | Median |
|---|---|---|
| A, A, B | 0.1, 0.4, 0.4, 0.5, 0.5 | 0.40 |
| B, B, B | 0.1, 0.1, 0.1 | 0.10 |
| C, B, A | 0.1, 0.3, 0.4, 0.5 | 0.35 |
| C, C, B | 0.1, 0.3, 0.3 | 0.30 |

Do this 10,000 times. Cut off the lowest 2.5% and the highest 2.5% of the
medians. What is left is the **95% range**. A wide range means the answer depends
a lot on which rivers were tested. With only three basins it is very wide.

The same is done for a **gain**: for each camera, one method's score minus
another's, then the median of those differences and its range. If the whole range
is above 0, the first method really does seem better.

## 5. Why the cameras are split by basin

The model learns from some cameras and is tested on others. The claim is "it
works on a river it has never seen", so the test cameras must really be unseen.

Suppose we split camera by camera. Two cameras a few miles apart could land one
in training and one in the test. They show the same flood on the same day, with
similar banks and light. The model could learn that day's look in training and
"recognize" it in the test. The score would be too good, and nothing on the page
would show it. That is a **leak**.

So whole basins go to one group only:

| Group | What it is for |
|---|---|
| Training | Fitting the model |
| Practice | Every choice: settings, model, cutoffs |
| Final test | Read once, at the end |

Practice is separate from the final test because choosing is a kind of learning.
If you try 12 settings and keep the best on some cameras, its score on those
cameras is flattering. The final test has had no say in anything.

### How the split is made

An earlier small trial (the pilot) already looked at some cameras, so their
basins can't be in the final test. The same goes for two more cameras whose
photos were looked at while building the step that covers captions. They are
listed in `rules/seen_sites.json`, and count as pilot sites below.

1. Every basin with no pilot site goes to the final test.
2. The other basins are shuffled with a fixed random seed. Go through them: a
   basin goes to practice if practice would still hold 70 cameras or fewer,
   otherwise to training. Only cameras that moved 1 foot or more count, and a
   basin with none goes to training, where its cameras are still useful.
3. A practice or final-test camera whose level moved less than 1 foot is dropped,
   because its pairs are mostly noise. Training keeps every camera.

A pilot camera that later turned out unusable still marks its basin: the basin
was looked at, whatever became of that camera.

Now and then the photo service refuses to list a camera's photos at all. Such a
camera can be left out by name. It joins no group, and the split file lists it,
so the choice can be seen.

A tiny case, with practice limited to 3 cameras. Basin X has no pilot site and
two cameras, one that moved 2 ft and one that moved 0.4 ft. Basins Y and Z have
pilot sites, with 2 moving cameras each, and the shuffle puts Z first.

- X: one camera to the final test, the 0.4 ft one dropped.
- Z: 0 + 2 <= 3, so practice.
- Y: 2 + 2 > 3, so training.

The split is then **locked**: a checksum (a fingerprint of a file's bytes) of the
split, the scoring code and the rules is saved before any training. Change one
character and the fingerprint no longer matches. The code also refuses to hand
out final-test levels until the one final-test script asks for them.

## Condensed notes

- The model gives each photo a number; only the order matters.
- Rank score = (right - wrong) / pairs with different levels. 1 perfect, 0
  guessing, -1 backwards.
- Equal gauge levels: pair left out. Tied model scores: earns 0.
- Pairs right out of 100 = 100 x (1 + score) / 2.
- Fewer than 10 usable pairs: no score, not 0.
- Close-date: days of the year at most 30 apart, wrapping at New Year, any year.
  It takes away most of the calendar's help.
- Headline number: median over cameras of the close-date score.
- 95% range: resample whole basins with replacement 10,000 times; take the 2.5th
  and 97.5th percentiles of the medians.
- Gain: per-camera difference first, then the median. Not the difference of two
  medians.
- Split by basin, not camera, or neighboring cameras leak answers.
- Train to fit, practice to choose, final test to report, once.
- Basins with no pilot or seen site make the final test; level change under 1 ft is
  dropped from practice and final only.
- A pilot basin with no camera that moved 1 ft goes to training.

## Try it

Write the functions in `exercises/ex_01.py`, then run

```sh
.venv/Scripts/python -m pytest exercises/test_01.py
```
