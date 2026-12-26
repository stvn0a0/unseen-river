# Lesson 3: saying "cannot tell"

Nothing here assumes you have seen any of this before. Lesson 1 explains the
score, and Lesson 2 how the model learns to give each photo one. This one is about
when the model should keep quiet.

## 1. The story: the friend who is always sure

You show two friends pairs of river photos and ask which shows higher water.

The first friend answers every time, in the same confident voice. When the water
rose by four feet, they are right. When the two photos look identical, they still
say "the left one!", and you can't tell that this time they are guessing.

The second friend says "the left one, easy", or "the left one, I think", or "no
idea". This friend is more useful although they see no better. You know when to
believe them.

We want the second friend. That takes three things: a number for how sure the
model is, a check that the number is honest, and a line below which it says
"cannot tell".

## 2. The gap

The model gives each photo a score. The **gap** is the difference between the two,
without its sign: scores of 1.3 and 3.3 have a gap of 2.

A big gap means the two photos look very different to the model. A gap of 0 means
it has no opinion. But the size of a gap has no unit. Is 2 a lot? For one model
2 is huge and for another it is nothing. So a gap can't be shown to anyone yet.

## 3. From a gap to a probability

We want a rule that turns a gap into "the chance that I am right":

- a gap of 0 gives 0.5, a coin flip;
- a bigger gap gives a bigger chance;
- it never passes 1.

The **sigmoid** does this. You met it in Lesson 2:

    probability = 1 / (1 + e^(-gap / scale))

The **scale** says how big a gap has to be before it means something.

| Gap | scale 0.5 | scale 2 | scale 8 |
|---|---|---|---|
| 0 | 0.500 | 0.500 | 0.500 |
| 1 | 0.881 | 0.622 | 0.531 |
| 2 | 0.982 | 0.731 | 0.562 |
| 4 | 1.000 | 0.881 | 0.622 |
| 8 | 1.000 | 0.982 | 0.731 |

A small scale is a bold model: a gap of 2 means "98% sure". A large scale is a
cautious one: the same gap means "56%".

**Pause.** Does the scale change which photo the model picks?

No. The pick is the photo with the higher score. The scale only changes how sure
the model claims to be.

## 4. Choosing the scale: what really happened

We don't choose the scale by taste. We have practice cameras, where the gauge says
who was right. A good scale is one under which what really happened is not
surprising.

Five pairs. The model's gap, and whether it was right:

| Pair | Gap | Right? |
|---|---|---|
| 1 | 0.5 | no |
| 2 | 1 | yes |
| 3 | 2 | no |
| 4 | 3 | yes |
| 5 | 4 | yes |

For one scale, give each pair the chance it put on **what happened**: the
probability if the model was right, 1 minus the probability if it was wrong.
Multiply the five. That product is the **likelihood** of the scale.

| Scale | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Pair 5 | Product |
|---|---|---|---|---|---|---|
| 0.5 | 0.269 | 0.881 | 0.018 | 0.998 | 1.000 | 0.0042 |
| 1 | 0.378 | 0.731 | 0.119 | 0.953 | 0.982 | 0.0308 |
| 2 | 0.438 | 0.622 | 0.269 | 0.818 | 0.881 | 0.0528 |
| 4 | 0.469 | 0.562 | 0.378 | 0.679 | 0.731 | 0.0494 |
| 8 | 0.484 | 0.531 | 0.438 | 0.593 | 0.622 | 0.0416 |

Scale 0.5 is punished hard by pair 3: it was 98% sure and wrong. Scale 8 is never
caught out, but it also gets little credit when it is right. The best scale is in
between. The code finds it exactly: 2.36, with a product of 0.0535. This is called
a **maximum-likelihood fit**. Making the product as large as possible is the same
as making Lesson 2's loss as small as possible.

Two strange cases:

- **A model no better than guessing.** The more cautious, the better, without end.
  We stop at 1000 times a typical gap, where every probability is about 0.5.
- **A model that is never wrong.** The bolder, the better, without end. We stop at
  a typical gap divided by 1000.

And a pair with a gap of 0? Its probability is 0.5 at every scale, so it has no
say in the choice.

## 5. The cutoff

Now every pair has a probability. We answer the pairs **at or above** a cutoff and
say "cannot tell" for the rest. A high cutoff answers little and is often right. A
low one answers a lot and is right less often.

Our rule: take the **lowest** cutoff whose answered pairs are at least 80% right.
Lowest, because among honest choices we want to answer as much as we can.

Which pairs? The practice pairs we fit on are close in date (at most 30 days of
the year apart) and have different levels. So "80% right" is about pairs like
those. It promises nothing about photos from different seasons, and a pair with
equal levels has no right answer.

Ten pairs, the surest first. Read each row as "what if the cutoff were here?"

| Cutoff | Right? | Answered | Right among the answered |
|---|---|---|---|
| 0.95 | yes | 10% | 1/1 = 100% |
| 0.90 | yes | 20% | 2/2 = 100% |
| 0.86 | yes | 30% | 3/3 = 100% |
| 0.81 | no | 40% | 3/4 = 75% |
| 0.77 | yes | 50% | 4/5 = 80% |
| 0.72 | yes | 60% | 5/6 = 83% |
| 0.66 | no | 70% | 5/7 = 71% |
| 0.61 | no | 80% | 5/8 = 63% |
| 0.56 | yes | 90% | 6/9 = 67% |
| 0.52 | no | 100% | 6/10 = 60% |

The cutoff is **0.72**: it answers 60% and is right on 83% of those.

Look at 0.81. The accuracy drops to 75% there and then recovers. So we can't walk
down the table and stop at the first bad row. We look at all rows and take the
lowest good one.

### When the model is rarely sure

A model could reach 80% only by answering almost nothing. "Right 100% of the time,
on 1 pair in 20" is not worth much. So there is a **floor**: answer at least 1 pair
in 5. If 80% would answer less than that, or is never reached, we answer the
smallest share that is at least 20%, and say how often it is right.

**Pause.** In ten pairs at the same probabilities as above, the answers are yes,
no, yes, no, no, yes, no, yes, no, no. What is the cutoff?

Only the first row reaches 80%, and it answers 10%, under the floor. So the cutoff
is 0.90: it answers 20% and is right on 50%. We say 50%, not 80%.

**Ties.** Pairs with the same probability can't be split: a cutoff takes all of
them or none. And pairs at exactly 0.5 have equal scores. They count as half right
and as pairs that exist, but there is no photo to name, so they are never
answered.

## 6. Every camera counts the same

Camera A has 90 practice pairs at probability 0.6, all wrong. Camera B has 10 at
0.9, all right. Counting pairs, answering everything is right 10% of the time.

But the score in Lesson 1 gives each camera one vote, and so do we: each camera's
pairs share a weight of 1. Now A's pairs weigh 1/90 each and B's 1/10. Answering
only the 0.9 pairs answers half of the weight and is right every time. Answering
everything is right 50% of the time.

**Pause.** Why not count pairs?

A camera with many photos would set the scale and cutoff by itself, and the model
is meant for any river.

## 7. Is "80% sure" true?

The fit has one number to turn, so it can't be honest everywhere unless the sigmoid
suits the model. We check: group the pairs by the probability they were given, and
count how often each group was right. This is a **calibration** table.

| Probability | Average probability | Right | |
|---|---|---|---|
| 60 to 70% | 65% | 64% | honest |
| 80 to 90% | 85% | 71% | too sure |

(Made-up numbers.) `scripts/06c_abstain.py` prints this table for our model.

Note two things. "At least 80% right" is about all answered pairs together: a pair
just above the cutoff may be right far less than 80% of the time. And the scale and
cutoff are fitted on practice cameras, then **frozen**. The final test uses them as
they are. If it is right less often there, we report that, and don't fit again.

## Condensed notes

- gap = |score of one photo - score of the other|. It has no unit.
- probability = 1 / (1 + e^(-gap / scale)). Gap 0 gives 0.5.
- The scale changes how sure the model sounds, never which photo it picks.
- Fit the scale by maximum likelihood: multiply the chances given to what really
  happened, and take the scale with the largest product.
- Guessing model: scale as large as we allow. Never wrong: as small as we allow.
- Answer if probability >= cutoff, else "cannot tell".
- Cutoff: the lowest whose answered pairs are at least 80% right. Check every row,
  because accuracy goes up and down.
- "80% right" is about pairs close in date with different levels, the ones we fit on.
- Floor: answer at least 20% of pairs, and report the true accuracy there.
- Equal probabilities go together. Equal scores count as half right and are never
  answered.
- Each camera has a total weight of 1. Fewer than 10 usable pairs: left out.
- Always show how often it answers beside how often it is right.
- Calibration table: does "85% sure" come out right about 85% of the time?
- Fit on practice cameras, freeze, then use unchanged.

## Try it

Write `pick_cutoff` in `exercises/ex_03.py`, then run

```sh
.venv/Scripts/python -m pytest exercises/test_03.py
```
