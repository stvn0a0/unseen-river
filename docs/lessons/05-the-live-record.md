# Lesson 5: testing it again every day

Nothing here assumes you have seen any of this before. Lesson 1 explains the score
and the final test. This one is about why a finished test isn't the end, and how to
keep score in public without fooling anyone.

## 1. The story: the weather forecaster

A forecaster shows you a folder: "Here are last year's forecasts, and I was right 74
times of 100." You believe them, mostly. But they made the folder themselves. Did
they leave out a bad month? Did they look at the weather first? You can't tell.

Another forecaster writes tomorrow's forecast on a board in the town square, every
day, and never wipes it. After a month you don't need to believe anything. You can
read it.

The final test is the folder. We were careful: rules first, everything frozen, one
run. But a stranger has to trust that. The **live record** is the board. The model
has been frozen since December 25, 2026, and each day brings photos that didn't
exist then. Nobody could have tuned it to them.

## 2. One day

Every day, for each of the 105 test cameras:

1. Take the newest photo from around midday.
2. Take the gauge's reading next to it, at most 30 minutes away.
3. Cover the text on the photo, and let the frozen model give it a score.
4. Compare it with the same camera's photos from the 30 days before. For each: does
   the photo with the higher score have the higher water?

Pairs with equal readings have no right answer, so they are left out. Equal scores
count as half right, because a coin would do as well.

> **Pause.** On the first day, what is the new photo compared with?
>
> With the 30 days before the record began. They are filled in once and marked as
> background. A pair of two background photos never counts, because both were there
> before the record.

## 3. Which day is it?

This sounds like a silly question. It broke the first two trial runs.

The first run looked in the early afternoon. Gauges send their readings about an hour
late, so the newest photos had no reading yet.

The second was planned for the evening, but GitHub started it almost six hours late.
By then it was after midnight at 74 of the cameras. The job looked for midday photos
of a day that had just begun, and found almost none.

The mistake was to ask "what is today?" at all. The better question is: **which was
the last day that is over?** At each camera a day counts as over at 17:00 by the sun,
two hours after midday ends. That answer stays the same for 24 hours, so a late start
changes nothing. And if a run is missed altogether, the next one makes up for it, up
to a week. A day that nobody made up for in time is lost, and the record says how many
there are.

One more trap: a run that starts on time while the photo service is down. It would
find almost nothing, write that down, and the empty day would stay for good. So a day
with fewer than 60 cameras is not saved yet. The next run tries it again, and only
when the week is over is it recorded as it is.

> **Pause.** Isn't that picking days? What if we threw back the ones we didn't like?
>
> It would be, if the rule looked at the result. It looks only at how many cameras
> answered, which it knows without any score, and the same rule holds every day.

A rule for any job that runs by itself: it will start late, start twice, and
sometimes not start. Write it so that none of these matters.

## 4. The running number

After ten days, camera A has 300 pairs and camera B, which was often broken, has 20.
The model got 240 of A's right and 10 of B's.

```
all pairs together:   (240 + 10) / (300 + 20)    = 78 of 100
average over cameras: (240/300 + 10/20) / 2      = 65 of 100
```

Which is fair? We want to know how the model does on *a camera*, so each camera counts
the same: 65. Otherwise the cameras that work best would speak for all.

The final test's 74 was counted in yet another way: it is the *middle* camera, with
half of them above it and half below. As an average, the final test gave 72. Compare
the live number with that one.

## 5. Many pairs, little news

One new photo makes up to 30 pairs, so a day can make well over 2,000. That sounds
like a lot. But all pairs of one camera on one day share the same new photo. If that
photo is fogged, all 30 are wrong together, for one reason.

And tomorrow's water is much like today's. So ten days are far fewer than ten
independent tests. That is why the page says "a few days say little" for the first
week, and why the number of days stands next to the number of pairs.

## 6. Never change a day

The record is worth something only if a bad day stays in it. Three things see to that:

- A day is a file. The job creates new files and refuses to touch one that is there.
- The files are on a public branch. Git keeps every version, so a change would show.
- What is missing is written down, with the reason, instead of being skipped.

The USGS may correct readings later. We keep the reading as it was on the day, and say
that recent ones are provisional.

## Condensed notes

- Final test: a folder you have to trust. Live record: a board anyone can read.
- Frozen model + new photos = nobody could have tuned it to the answers.
- New photo against the same camera's 30 days before. Equal levels: left out. Equal
  scores: half right.
- Background days are compared with, never counted.
- Ask for the last day that is over, not for today.
- A job that runs by itself starts late, twice, or not at all. None of it may matter.
- A day that few cameras answered waits and is tried again. The rule may look at how
  many answered, never at the score.
- Average over cameras, so that each camera counts the same. Compare an average with
  an average (72), not with the middle camera (74).
- Pairs that share a photo are right or wrong together. Many pairs aren't much news.
- Write a day once. Write down what is missing, and why.

## Try it

Write `compare`, `days_to_do` and `summary` in `exercises/ex_05.py`, then run

```sh
.venv/Scripts/python -m pytest exercises/test_05.py
```
