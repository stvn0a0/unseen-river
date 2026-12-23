# Lesson 2: learning from pairs

Nothing here assumes you have seen any of this before. Lesson 1 explains what a
score is for and how it is graded. This one is about how the model learns.

## 1. The story: two people on two bridges

You are on a bridge in Ohio and a friend is on one in Oregon. You both want to
teach a newcomer to judge how high a river is from photos.

First try: feet. "This photo is 4 feet." But the Ohio gauge counts from the river
bed and the Oregon gauge from some old mark on a wall. Your 4 feet is a trickle,
theirs is a flood. The newcomer sees two very different rivers with the same
number, and learns nothing.

Second try: lay two photos of **the same river** side by side and say "this one is
higher". That sentence means the same thing in Ohio and in Oregon. It needs no
feet and no zero mark.

That is the whole idea. We never tell the model how high the water is. We show it
two photos from one camera and tell it which one is higher, many thousands of
times, over many rivers.

## 2. From two scores to one number: the lead

The model gives each photo one score. For a pair, only the difference matters:

    lead = score of the photo that is really higher - score of the other one

- A lead of +2: right order, and clearly so.
- A lead of 0: no opinion.
- A lead of -2: wrong order, and sure of it.

**Pause.** The model gives photo A 7.0 and photo B 6.5, and the gauge says B is
higher. What is the lead?

It is 6.5 - 7.0 = -0.5. The higher photo always comes first, whichever was called
A. Now add 100 to both scores: 106.5 - 107.0 is still -0.5. So a camera whose
scores all sit high or low costs nothing. That is what we want, because a score
means nothing except beside another one from the same camera.

## 3. The loss: how unhappy to be

A **loss** is one number that says how badly the model did. Learning means making
it smaller.

Could we use "0 if right, 1 if wrong"? Picture standing blindfolded on a flat
floor and being told to walk downhill. Every direction feels the same. Move a
score a tiny bit and the 0 or 1 usually doesn't change at all, so there is no hint
about which way to go. We need a slope.

So we use this, called **softplus** of minus the lead:

    loss = ln(1 + e^(-lead))

| Lead | Loss | Chance given to the right answer |
|---|---|---|
| 3 | 0.049 | 0.953 |
| 2 | 0.127 | 0.881 |
| 1 | 0.313 | 0.731 |
| 0 | 0.693 | 0.500 |
| -1 | 1.313 | 0.269 |
| -2 | 2.127 | 0.119 |
| -3 | 3.049 | 0.047 |

Read it from top to bottom. A good lead costs almost nothing. No opinion costs
0.693, which is ln 2. A bad lead costs about as much as its size.

The last column says where the formula comes from. Turn the lead into a chance
with 1 / (1 + e^(-lead)). The loss is minus the logarithm of that chance. A model
that says "88% sure" and is right pays 0.127. One that says "12%" for what turned
out to be true pays 2.127.

**A batch.** We take several pairs at once and average. Say the first pair has a
lead of 0.7 and the second a lead of -0.3:

    (0.403 + 0.854) / 2 = 0.629

**Worth remembering:** 0.693 is the score of someone who knows nothing. If the
training loss sits at 0.693, the model has learned nothing.

## 4. The nudge

How hard does each pair push? The slope of the loss gives the answer:

    push = 1 - chance given to the right answer

At a lead of 3 the push is 0.047: "fine, leave it". At 0 it is 0.5. At -3 it is
0.953, close to the most it can be, which is 1. So the model spends its effort on
the pairs it gets wrong, and one hopeless pair can't push harder than 1.

The higher photo's score is pushed up and the other's is pushed down, by the same
amount.

### Two steps by hand

A model with a single number inside, w. Its score is w times "how much brown water
is in the photo". Photo A, really the higher one, has 3. Photo B has 1. We start
at w = 0 and use a learning rate of 0.1.

| Step | w | Lead = 3w - 1w | Loss | Push | Change = 0.1 x push x (3 - 1) |
|---|---|---|---|---|---|
| start | 0 | 0 | 0.693 | 0.500 | +0.100 |
| 1 | 0.100 | 0.200 | 0.598 | 0.450 | +0.090 |
| 2 | 0.190 | 0.380 | 0.521 | | |

The loss falls and the push gets gentler. The real model does the same with many
numbers in place of one: it has about 90 million, and we adjust about 30 million
of them (with 4 blocks trained).

**Pause.** What if both photos had 3? Then the change is 0.1 x push x 0 = 0.
Whatever two photos have in common teaches nothing. The camera, the bridge and the
far bank are the same in both, so the model is left with what changed.

## 5. Which pairs to show

A good teacher picks the examples. The rules here:

1. **Both photos from one camera.** Section 1 says why.
2. **Not too close a call.** The two levels must differ by at least 5% of that
   camera's range. If a river went from 2 ft to 12 ft, that is 0.5 ft. Below it,
   the picture often shows nothing, and the "answer" is noise.
3. **Half of the pairs are close-date** (days of the year at most 30 apart). On the
   rest the model could learn "green leaves mean low water", and be right a lot
   without looking at the river. Close-date pairs take that trick away.
4. **Every camera equally often**, however many photos it has. Otherwise the model
   would mostly learn a few well-photographed rivers.

Some cameras have only one kind of pair. They give what they have, and the others
make up for it. Four cameras with 100 pairs each make 400 pairs, so 200 should be
close-date. If one camera has only close-date pairs, it gives 100 of them, and the
other three share the 100 that are left: 33, 33 and 34 each. Every camera still
gives 100 pairs, and the total is still half and half.

## 6. Small changes to the photos

Show the same photo in slightly different light and the model learns that light
isn't water. So each photo gets a small random change of brightness and color, **its
own**, different from its partner's.

The photo is also cut a little at the edges. Here **both photos of a pair get the
same cut**.

**Pause.** Why not a different cut for each? Because a cut that drops the bottom of
one photo moves the water line in it, although the river did not move. We would be
teaching the model with false evidence.

There are no mirror images either.

## 7. What is allowed to change

We start from a vision model that has already seen millions of pictures. It is a
stack of 12 blocks. The first ones see edges and textures, and the last ones see
whole things. We keep the first ones **frozen** and adjust only the last few, with
very small steps, so that it doesn't forget what it knows.

On top sits our own last step, the **head**, which turns features into one score.
It starts from zero, so it has nothing to forget, and learns 100 times faster.

The steps grow for the first 5% of training, then shrink slowly to almost nothing,
like a car that pulls out gently and brakes gently.

One pass over the planned pairs is an **epoch**. The number of epochs is fixed
beforehand. We don't peek at the practice cameras after each one and stop at the
best moment. That would be choosing by the practice score again and again, and
Lesson 1 says what that does: the score becomes flattering.

## 8. Stopping and going on

Training takes hours on a PC with other work to do, so it can be killed at any
moment. After every epoch it saves all it needs. And the random choices of epoch 5
depend only on the seed and the number 5, not on what happened before. So a run
that was killed in epoch 5 starts epoch 5 again and draws the very same pairs.

## Condensed notes

- Train on "which is higher", not on feet: gauges have different zeros.
- lead = score of the higher photo - score of the lower photo.
- loss = ln(1 + e^(-lead)) = softplus(-lead), averaged over the batch.
- Lead 0 gives ln 2 = 0.693: the loss of a model that knows nothing.
- Same as minus the log of the chance given to the right answer, where
  chance = 1 / (1 + e^(-lead)).
- push = 1 - chance. Big for wrong pairs, near 0 for clear ones, never above 1.
- "0 if right, 1 if wrong" can't be used to learn: it has no slope.
- Adding a constant to all of a camera's scores changes nothing.
- Pairs: one camera, at least 5% of its range apart, half close-date, every camera
  equally often.
- Same crop for both photos, separate light for each, no mirroring.
- Frozen early blocks, small steps for the last ones, 100 times larger steps for
  the head.
- Fixed number of epochs; practice cameras are never looked at during training.
- An epoch's random choices come from (seed, epoch), so a resumed run matches an
  unbroken one.

## Try it

Write the function in `exercises/ex_02.py`, then run

```sh
.venv/Scripts/python -m pytest exercises/test_02.py
```
