import assert from "node:assert/strict";
import { test } from "node:test";
import { liveWords } from "../site/live.js";

const record = { began: "2026-12-30", day: "2027-01-12", days: 14, cameras: 98, pairs: 31_204, model: 0.7249, season: 0.548, lost: 0,
  today: { cameras: 92, pairs: 2300, model: 0.7, season: 0.5 }, missing: { "no photo": 8, "no reading": 5 } };
const on = (day) => new Date(`${day}T20:00:00Z`);

test("the running numbers are told", () => {
  const words = liveWords(record, 105, on("2027-01-13"));
  assert.equal(words.numbers, "Since December 30, 2026: 14 days and 31,204 pairs. As an average over the cameras, the model puts 72 of 100 in the "
    + "right order. Going by the time of year gets 55.");
  assert.equal(words.day, "Last day checked: January 12, 2027. 13 of the 105 cameras are missing from it: 8 had no photo, 5 had no reading.");
});

test("a few days are called a few days", () => {
  const words = liveWords({ ...record, days: 1, pairs: 2300 }, 105, on("2027-01-13"));
  assert.match(words.numbers, /^Since December 30, 2026: 1 day and 2,300 pairs\./);
  assert.match(words.numbers, /That is early: a few days say little\.$/);
  assert.doesNotMatch(liveWords({ ...record, days: 14 }, 105, on("2027-01-13")).numbers, /early/);
});

test("the page shows the last good day, and says when the check has stopped", () => {
  assert.doesNotMatch(liveWords(record, 105, on("2027-01-14")).day, /newer/); // a day is checked up to a day and a half later
  assert.match(liveWords(record, 105, on("2027-01-15")).day, /^Last day checked: January 12, 2027\. No newer day has been saved\. 13 of/);
});

test("days that were lost are told", () => {
  assert.doesNotMatch(liveWords(record, 105, on("2027-01-13")).day, /never checked/);
  assert.match(liveWords({ ...record, lost: 1 }, 105, on("2027-01-13")).day, / 1 earlier day was never checked, so it is left out\.$/);
  assert.match(liveWords({ ...record, lost: 3 }, 105, on("2027-01-13")).day, / 3 earlier days were never checked, so they are left out\.$/);
});

test("nothing is claimed before there are pairs", () => {
  const words = liveWords({ ...record, pairs: 0, cameras: 0, model: null, season: null }, 105, on("2027-01-13"));
  assert.equal(words.numbers, "It has begun, but there are no pairs to compare yet.");
});

test("a full day has nothing missing", () => {
  assert.equal(liveWords({ ...record, missing: {} }, 105, on("2027-01-13")).day, "Last day checked: January 12, 2027. All 105 cameras are in it.");
  assert.match(liveWords({ ...record, missing: { "broken photo": 1 } }, 105, on("2027-01-13")).day,
    /1 of the 105 cameras is missing from it: 1 had a broken photo\.$/);
});
