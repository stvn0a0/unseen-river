# The live record

One file for each day in `days/`, added by a daily job in the [main branch](https://github.com/stvn0a0/unseen-river).
The model has been frozen since December 25, 2026. A day that is here is never changed, and git shows it.

- `shots`: each test camera's newest midday photo of the day, the gauge's reading in feet, the model's score, and the
  score of a guess that knows only the time of year. Only the order of scores from one camera means something.
- `missing`: why a camera has no shot that day.
- A day with fewer than 60 shots isn't saved at first. Later runs try it again for a week, and then it is recorded as it
  is. That looks only at how many cameras answered, never at how the model did.
- `background`: true for the 30 days before the record began. New photos are compared with them, but they are never
  counted themselves.
- `latest.json`: the numbers on [river.stvn0a0.dev](https://river.stvn0a0.dev), worked out from all days. `model` and
  `season` are the shares of pairs in the right order, as averages over the cameras, and `lost` is how many days nobody
  recorded in time.

Photos and gauge readings: US Geological Survey. Recent readings are provisional.
