# Lesson 4: picking fair pairs without peeking

Nothing here assumes you have seen any of this before. Lesson 1 explains the
score, and Lesson 3 when the model keeps quiet. This one is about a small thing
that is easy to get wrong: choosing which photos the game shows.

## 1. The story: the friend who writes the quiz

A friend invites you to a quiz against their clever parrot. You lose badly. Then
you find out how the friend wrote it: they asked the parrot a thousand questions
and kept the seventy it got right.

Nothing in that quiz was a lie. Every question was real, and so was every answer.
But it says nothing about the parrot. The cheating happened before the first
question was asked, in the **choosing**.

Our game has the same problem. There are about two million pairs of photos to
choose from. Pick the right seventy and the model looks like a genius. Pick others
and it looks like a fool. So how do you pick seventy, and how does anyone else know
you were fair?

## 2. Write the rule first, then let chance choose

The answer has three parts.

1. **A rule, written down before looking.** `rules/GAME.md` was committed before
   the first pair was drawn. Git shows the order.
2. **Chance picks among the pairs that fit.** Nobody's taste is involved.
3. **A fixed seed.** A computer's "random" numbers come from a starting number, the
   seed. Seed 2026 gives the same seventy pairs every time, so anyone can repeat
   the draw. It also ties your hands: you can't draw again until you like it.

> **Pause.** Someone draws with seed 1, dislikes the pairs, and tries seed 2. Each
> draw was random. Is the result still fair?
>
> No. They chose the seed by looking at the result, so they chose the pairs. That
> is why the script refuses to replace pairs that are already there.

The rule never mentions the model's answers, and the code can't use them:
`pick()` is given only times and gauge levels.

## 3. What could give the answer away?

A fair pair should be answered by looking at the **water**. So for each thing that
isn't water, ask: could it help?

| What could help | What the rule does |
|---|---|
| Green leaves in one, snow in the other | At most 30 days apart |
| Long shadows in one, noon light in the other | At most 60 minutes apart in time of day |
| The date printed on the photo | Covered until you have guessed |
| "It's usually the left one" | A coin decides which photo is A |
| The file's name | A random id, with no place or date in it |

And one more: the gauge has to say they are at least 1 foot apart. With an inch
between them nobody could tell, and the game would only be a coin toss.

## 4. Time of day, and a trap at midnight

"At most 60 minutes apart in time of day" sounds like: take the clock times and
subtract. Here is the trap. All our times are in UTC, the world's common clock. Noon
in Alaska is about 22:00 UTC, and 3 PM there is past midnight, on the next UTC day.

Take one photo at 23:50 UTC on March 1, and one at 00:10 UTC on March 9. The clock
times are 23 hours and 40 minutes apart. The true difference in time of day is 20
minutes.

So don't use clock times at all. Take the whole time between the photos and round it
to days:

```
time between  = 7 days and 20 minutes
rounded       = 7 days
what is left  = 20 minutes     <- the difference in time of day
```

It works across midnight and for photos in either order.

## 5. One pair per camera

Why not take the best two or three from each river? Because pairs from one camera
are alike. If the model can't read a foggy camera, three pairs from it are three
wrong answers for one reason. Seventy pairs from seventy cameras tell you much more
than seventy pairs from ten.

## 6. The game isn't the test

After the game you may say: the model got 9 of 10, but the test says 74 of 100. Which
is right? Both. The game's pairs are at least a foot apart, so they are **easier**.
The test counts every pair with different levels, even half an inch. The page has to
say this, or it would flatter the model.

And 60 pairs are few. How far can luck carry a score? A handy rule for a share p out
of n tries:

```
typical luck  = sqrt(p * (1 - p) / n)
p = 0.75, n = 60:  sqrt(0.75 * 0.25 / 60) = 0.056
95% range     = about 2 times that, so 75% plus or minus 11
```

So if you get 45 of 60 and the model gets 49, that is 75% against 82%. The gap is
well inside what luck can do. (Both answer the same pairs, which helps a little, but
not enough.)

## 7. Playing blind

I play all the pairs before seeing any answer, once. If I had seen the results
first, or played twice, my score would measure my memory. Only after the last answer
do I look for faces and license plates, and pairs I remove are counted on the page.
Removing pairs after seeing who won would be the friend with the parrot again.

## Condensed notes

- Cheating by choosing: every item is real, but the selection isn't fair.
- Rule first, committed. Then a random draw with a fixed seed. Never a second draw.
- The picker sees times and levels, never the model's answers.
- For everything that isn't water, ask whether it gives the answer away.
- Time of day: time between the photos, minus the nearest whole number of days.
- A coin decides which photo is A, or the position becomes a hint.
- One pair per camera, because pairs from one camera fail together.
- The game's pairs are 1 foot apart or more, so its score is higher than the test's.
- Luck for a share: sqrt(p(1 - p)/n). With 60 pairs the 95% range is about 11 points
  each way.
- Play blind, once. Remove pairs without knowing who was right, and say how many.

## Try it

Write `eligible` and `pick` in `exercises/ex_04.py`, then run

```sh
.venv/Scripts/python -m pytest exercises/test_04.py
```
