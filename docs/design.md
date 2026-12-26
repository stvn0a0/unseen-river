# Can one model read a river it has never seen? Design

## 1. What this is

**In one sentence.** "I trained one model to tell which of two river photos shows higher water, then tested it once on about 100 rivers it had never seen, against the government's own gauges."

**The first ten seconds.**

```
┌──────────────────────────────────────────────────────────┐
│  Which photo shows higher water?                         │
│  ┌───────────────────────┐  ┌───────────────────────┐    │
│  │                       │  │                       │    │
│  │        photo A        │  │        photo B        │    │
│  │                       │  │                       │    │
│  └───────────────────────┘  └───────────────────────┘    │
│        [ A ]        [ Can't tell ]        [ B ]          │
│  Same camera, 9 days apart. The model never saw          │
│  this river in training.                                 │
├──────────────────────────────────────────────────────────┤
│  after a tap:                                            │
│  You: B ✓     Model: B ✓ (unsure)   Gauge: B, +4.2 ft    │
│  You 3 of 4 · Model 3 of 4                    [ Next ]   │
└──────────────────────────────────────────────────────────┘
   One line below: Tested on N rivers it had never seen.
   Model __ of 100 pairs right · time-of-year guess __ of 100
```

Photos stack vertically on a phone. Below the game: the result chart, where it fails, how it works, and the live record.

**Success.** The final test runs once, by rules fixed beforehand, and is published whatever it says. A stranger can play within ten seconds. I can explain and change every part.

**Not goals.** A flood warning tool, water level in feet, night photos, or beating RiverSight at reading a known camera.

**What would make it a failure even if it works.** Overclaiming, a test that leaks, or code I can't explain.

## 2. The honest claim, and who gets credit

**The claim, once built:** one model, tested on about 100 US river cameras in river basins it never trained on, scored against the gauges and next to a time-of-year guess. "The largest test of this kind I could find" may be added only after repeating the search just before launch.

**Not new, and the page says so:**
- Vandaele and colleagues (2023) trained one network on 86 UK and Irish cameras and tested it on 4 unseen ones. The core idea is theirs.
- RiverSight (October 2026) reads levels on 84 of these cameras after tuning each one on its own gauge history.
- USGS Flow Photo Explorer trains photo-ranking models one camera at a time.
- CrowdWater runs a game comparing water levels in two photos.
- FloodCam, StageSight and Waterline read staff gauges, and some decline to answer.
- Photos and gauge readings: US Geological Survey.

## 3. The data

**Sources.** Photos from the USGS camera service, water levels from the new USGS gauge service (`api.waterdata.usgs.gov/ogcapi`). The old gauge service closes on 2027-02-22 and isn't used. The photo service's license field says US public domain, with a "for the most part" note in its docs.

**Which cameras.** One camera per gauge site. A camera qualifies if:
- its water-level series covers the period and was still reporting in December 2026 (some "matched" gauges stopped years ago)
- it has at least 12 months of photos and at least 200 daytime photos with a gauge reading within 30 minutes

**Which photos.** 2025-06-15 to 2026-12-15, 10:00 to 14:59 local sun time, 720-pixel versions. 200 random photos per camera. Training cameras also get up to 100 more from their highest and lowest water, because floods are rare in a random draw.

**Three groups, split by river basin.** Cameras on neighboring rivers share storms, so whole basins (USGS 4-digit basin codes, "HUC4") stay together.

| Group | Cameras, about | Used for |
|---|---|---|
| Training | 230 | Fitting the model |
| Practice test | 70 | Every choice: settings, model, thresholds |
| Final test | 100 | Read once, at the end |

- The final test comes only from basins with no pilot camera in them. A count found 143 candidate sites in 47 such basins. After dropping unusable ones and rivers whose sampled level moved less than 1 ft, I estimate about 100. If fewer than 80 are left, I stop and reconsider before changing the rule.
- These add up to about 400, which is what the pilot's drop-out rate suggests. Practice basins are drawn first, up to 70 cameras, and training gets the rest. If training falls under 180, I stop and reconsider.
- The 1 ft rule applies to the practice and final tests, not to training.
- All 108 pilot cameras go to training or practice.
- Two more cameras were looked at while building the caption cover (Kankakee River near Hanna, Indiana, and Minnehaha Creek at Minnetonka, Minnesota). Their sites are listed in `rules/seen_sites.json` and treated like pilot sites, so their whole basins stay out of the final test.
- Tidal rivers stay in, tagged, and are reported separately.
- All gauge data is downloaded first, because the final-test list depends on it. The list, filters, scoring code and rules are then committed before any model training. Final-test photos are downloaded too, but until the freeze the only thing run on them is a check for broken or blank files. Caption covering, snow flags and view-shift tags are built on training and practice photos, frozen, and run on final-test photos only at test time.

**Captions.** Photos carry dates, station names and sometimes temperature, in different places. Cropping isn't enough. An off-the-shelf text detector finds the text in each photo by itself, and those boxes are painted flat gray for every model and baseline. The text reader in the same package only counts letters, to confirm, widen or place a box. What the text says is never stored. It needs no other photos from that camera. A caption check (section 6) confirms it worked. If it turns out wrong on some final-test photos, that's reported under the bug rule in section 6, not quietly fixed.

**Being gentle.** One request at a time to the gauge service, waiting as long as it asks. The pilot needed 20 to 50 minute waits, so gauge data for about 400 cameras takes roughly one to three nights. The job saves after each camera and can resume. Photos come from public file storage at up to 4 at once. Total size: roughly 7 to 10 GB, kept in the repo's ignored `data` folder, never in cloud-synced storage. No API key is needed.

## 4. Where the truth comes from

The answer for each pair is the gauge reading closest to each photo, within 30 minutes. Gauges measure water with their own instruments, not the camera, so the truth is independent of the photos.

Limits to state on the page: recent readings are provisional, the gauge may sit a little upstream or downstream of the view, and pairs whose readings are equal have no right answer and are left out.

## 5. The method, from the basics

1. **A picture becomes numbers.** A vision model already trained on millions of images turns each photo into a list of numbers describing it.
2. **Numbers become one score.** A final layer turns that list into a single "how high is the water" score. The score means nothing alone, only against another photo from the same camera.
3. **Learning from pairs.** Show two photos from one camera. If the gauge says A was higher, nudge the model so A scores higher. Repeat over many pairs from many rivers. This is a pairwise ranking loss.
4. **Fine-tuning.** The simple version changes only the final layer. The full version also adjusts the vision model itself, with small steps so it doesn't forget what it knows.
5. **Saying "cannot tell".** The gap between two scores becomes a probability, adjusted on practice cameras so that "80% sure" is right about 80% of the time. Below a cutoff, the model says it can't tell. The cutoff is the lowest one that gets 80 of 100 answered close-date pairs right on the practice cameras. If that would answer fewer than 1 pair in 5, the cutoff is set to answer 1 in 5 and the page states how often those are right. How often it answers is always shown beside how often it's right.

**On a new camera it needs nothing but the two photos.** No gauge history and no earlier photos.

**Specifics.** PyTorch. Two candidate vision models, SigLIP2 base and DINOv2 base, both openly licensed; the practice cameras pick one. Input size is also chosen there, from 224 up to about 512 pixels. Training pairs are half close in date (within 30 days), so the calendar helps less. Small random changes to light and framing are fine in training, as long as both photos of a pair get the same framing change. Three training runs with different random seeds; the shipped model is one seed named in advance, not the best of three.

**A lesson from the pilot.** A compressed copy of the vision model scored 0.26 where the full one scored 0.35 on the same photos. So any smaller or faster version must be rechecked on the practice cameras, and must lose no more than 0.01, before it's used anywhere.

## 6. The test

**Simple methods it has to beat**, on the same chart:
1. Time of year only.
2. Time of year, weighted toward nearby training cameras.
3. Brightness and color.
4. Amount of water in the picture, from an off-the-shelf, openly licensed segmentation model.
5. The small trained layer.

"The time-of-year guess" in every rule below means both 1 and 2: the model has to beat each of them.

For reference, not as a rival: the small layer trained on 32 labeled photos from the same camera. It shows what a camera's own history is worth.

**The score.** For each camera, how well the model's order matches the gauge's (Kendall rank agreement: 0 is guessing, 1 is perfect), then the median over cameras. The page says it as pairs right out of 100. Ranges are 95%, made by resampling whole river basins.

**The headline number** is on close-date pairs (within 30 days), where the calendar barely helps. All pairs are reported next to it.

**Shortcut checks:**
- Close-date pairs only.
- Without snowy or icy photos (flagged automatically, with the flagger checked by eye on 100 practice photos).
- Caption check: scores with and without painted-over text should barely differ.
- Broken down by rivers, amount of change, tidal or not, region, and whether the view shifted.

**Pass or fail for the first milestone (practice cameras).**

| Outcome | Rule | What happens |
|---|---|---|
| Go | On close-date pairs, the best model beats the time-of-year guess by a median of at least 0.10, with the whole range above 0, and its all-pairs median is at least 0.35 | Continue |
| Stop | The range for that gain includes 0 or lies below it | Stop and decide before any more work |
| In between | Anything else | Review, write down a recommendation, then decide |

**Does the extra training earn its place?** The fine-tuned model ships if it beats the small layer on close-date pairs from practice cameras, with the whole range of the median gain above 0. The comparison uses the average of its three training runs. Otherwise the small layer ships and the page says the extra training didn't help. Both go through the final test and both results are published. Fine-tuning gets a fixed budget of 12 practice configurations, including the choice of vision model and photo size. Only the winning setup gets three runs.

**The final test, read once.** Three endings, all published:

| Ending | Rule | What the page leads with |
|---|---|---|
| Strong | All-pairs median at least 0.45, and on close-date pairs it beats simple methods 1 to 4, each with the whole range above 0 | "It can, more often than not" |
| Modest | It beats the time-of-year guess on close-date pairs with the whole range above 0, but misses "Strong" | "A little, and here's where" |
| Weak | Anything else | "Not yet, and here's what fooled it" |

If brightness or water amount does as well as the model, the first line of the results says so.

If a bug in the code stops the final run before there is a result, the smallest fix is made, the rehearsal and freeze are repeated, the finished steps are kept, and the result names both versions and the reason; no setting, model, photo or rule may change.

A bug found after the final test can be fixed, but both the old and new numbers are then published with the reason.

## 7. The game

- About 60 pairs from final-test cameras, picked after the test by a written rule: same camera, within 30 days, similar time of day, at least 1 ft apart, no more than 2 pairs per camera. The model's answers aren't used in the choice.
- The model always shows its best guess, marked "sure" or "unsure", so there's always an opponent. The unsure ones are its "cannot tell" answers.
- I play the pairs first, before any answers or failure gallery exist for me to see. Then I look through them and remove any that show a recognizable person, license plate or an unusable view. Removals are counted on the page.
- The opening pair is the clearest flood in the set. The rest come in random order, ten per round.
- Everyone's answers are kept only as totals per pair (A, B, can't tell). No names, cookies, addresses or visitor IDs are stored. The page shows how visitors did on the same pairs, and says they aren't a random sample.
- Selected photos are copied to our own hosting, credited to USGS, with captions covered during the guess and the original shown after.

## 8. The site and the live record

**Site.** One static page, dark theme, at `river.stvn0a0.dev`, on Cloudflare's free plan, with a small Worker and D1 database for the totals. It works on a phone and by keyboard, and doesn't rely on color alone. The footer says: not a flood warning tool, recent gauge values are provisional, link to official USGS and National Weather Service pages.

**Live record.** Once a day, a scheduled GitHub Actions job takes one new midday photo from each final-test camera, compares it with that camera's photos from the previous 30 days, checks the gauge, and adds the result to a public running total. The model is frozen, so nobody can say it was tuned to the answers. It runs on a normal processor and doesn't depend on my PC.
- If a camera or gauge is missing, that day is recorded as missing, not skipped silently.
- If the job fails, the page shows the date of the last good update.
- Risk: GitHub's machines share addresses, so the gauge service may refuse them without a key. The first step of that milestone tests this for three days. If it fails, the options are a free key, which needs a sign-up, or a weekly update.

## 9. Needs and risks

**Machine.** A 16 GB graphics card shared with other jobs: check it's free, use at most about 12 GB, save progress so a run can pause. About 20 GB of disk.

| Risk | What we do |
|---|---|
| Fine-tuning doesn't help | Ship the small layer and say so |
| The model reads snow, mud or light | Shortcut checks, published either way |
| Too few clean test cameras | Stop at 80 and reconsider |
| Someone publishes first | Repeat the search before launch; the live record and game still stand |
| Cameras move or get blocked | Tag view shifts, report them separately, don't hide them |
| The gauge service changes or refuses | Save raw replies, slow down, resume |
| It looks like a flood app | The game comes first, no map in version 1 |

## 10. Left out on purpose

- **C++ and faster inference.** Here it would delay the test without changing the answer.
- **Night photos, water level in feet, a camera map, a model running in the browser.** The photo storage also blocks web pages from reading its pixels.
- **Comparing both photos inside one network.** It may do better, but it's slower and harder to explain. It's the first thing to try later.
- **A paid vision-language model as a rival.** It would spend API credits.
- **A public promise of the test list before training.** The repo starts private, so an outsider can't verify the date. The live record covers that gap.
