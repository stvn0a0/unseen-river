# Earlier work

Searched on December 22 and 24, 2026, before the final test. RiverSight was checked again on December 26, before the game.

**What this project claims:** one model, trained on many USGS river cameras, puts photos in order of water
level on about 100 cameras in river basins it never saw, judged by the government's gauges.

**What it doesn't claim:** to be the first to read rivers from cameras, the first to rank photos by water, the
first to test on unseen cameras, or to give a level in feet.

I found no public model tested this way on this many unseen USGS cameras. That is the result of a search, not
proof that none exists.

## The closest

**Vandaele and others, 2023**: [Calibrated river-level estimation from river cameras using convolutional neural
networks](https://www.cambridge.org/core/journals/environmental-data-science/article/calibrated-riverlevel-estimation-from-river-cameras-using-convolutional-neural-networks/912B6F25D567B59C38C6D76185829F76).
One network trained on 86 cameras in the UK and Ireland and tested on 4 cameras it never saw. It is about as
accurate as another gauge within 50 km. This is the same core idea, tested on fewer cameras.

**Goodling and others, 2025**: [a low-cost approach to monitoring streamflow in small headwater
streams](https://hess.copernicus.org/articles/29/6445/2025/). People compare pairs of photos and say which shows
more flow, and a model learns to rank them. It covers 11 cameras at 8 sites, with a separate model for each site.
Its rank agreement (Kendall's tau) has a median of 0.75 in the period people labeled and 0.59 after it. Those
scores are for flow, on a site the model was trained on, so they can't be compared directly with the ones here.
I found no test on a new site. The idea comes from Gupta and others, 2022.

**RiverSight, October 2026**: [code and report](https://github.com/samsundar989/opencv-hackathon). It reads the
level in feet on 84 of the same USGS cameras, live. Its own figure for the typical error is 0.18 ft. It fits each
camera to months of that camera's gauge history, and says it does not yet work on cameras without a gauge. Its
last change was on October 27, 2026. For a camera with a history, it is the better tool.

## Others

- **FloodCam**: reads a staff gauge that is visible in the picture, and can decline to answer. I know it only
  from search results, because its page refuses automated visits.
- **[CrowdWater Game](https://crowdwater.ch/en/crowdwater-game/)**: people compare two photos of the same stream.
  The answer comes from other players' votes, not from a gauge.
- **[Work at one camera in Hermann, Missouri](https://mdpi.com/2306-5338/12/4/65)**, 2025: a network reads the
  gauge height from a USGS webcam it was trained on.
- **[A funded project on these USGS cameras](https://ciroh.ua.edu/research-project/leveraging-usgs-hydrologic-imagery-visualization-and-information-system-hivis-for-an-operational-monitoring-of-streamflow-using-computer-vision/)**:
  I found a river-ice model from it, but no published model of water level across sites. One could appear at any
  time.
