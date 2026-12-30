// The live record: how the frozen model has done on each new day since the record began.

import { dateWords } from "./game.js";

const EARLY = 7; // days, before which the numbers say little
const LATE = 3; // days since the last one checked. A day is checked up to a day and a half after it ends.

/** The record in words, for a page read at `now`. */
export function liveWords(record, cameras, now) {
  const { began, day, days, lost, pairs, model, season, missing } = record;
  const share = (part) => Math.round(100 * part);
  const numbers = pairs === 0 ? "It has begun, but there are no pairs to compare yet."
    : `Since ${dateWords(began)}: ${days} ${days === 1 ? "day" : "days"} and ${pairs.toLocaleString("en-US")} pairs. `
      + `As an average over the cameras, the model puts ${share(model)} of 100 in the right order. Going by the time of year gets ${share(season)}.`
      + (days < EARLY ? " That is early: a few days say little." : "");
  const reasons = Object.entries(missing);
  const gone = reasons.reduce((sum, [, count]) => sum + count, 0);
  const left = gone === 0 ? `All ${cameras} cameras are in it.`
    : `${gone} of the ${cameras} cameras ${gone === 1 ? "is" : "are"} missing from it: `
      + `${reasons.map(([reason, count]) => `${count} had ${reason.startsWith("no ") ? reason : `a ${reason}`}`).join(", ")}.`;
  const never = lost === 0 ? ""
    : lost === 1 ? " 1 earlier day was never checked, so it is left out." : ` ${lost} earlier days were never checked, so they are left out.`;
  const stopped = now - new Date(`${day}T00:00:00Z`) >= LATE * 86_400_000;
  return { numbers, day: `Last day checked: ${dateWords(day)}. ${stopped ? "No newer day has been saved. " : ""}${left}${never}` };
}

async function run() {
  const section = document.getElementById("live");
  try {
    const reply = await fetch("api/record");
    if (!reply.ok) return; // the section stays away
    const words = liveWords(await reply.json(), Number(section.dataset.cameras), new Date());
    document.getElementById("live-numbers").textContent = words.numbers;
    document.getElementById("live-day").textContent = words.day;
    section.hidden = false;
  } catch { /* the section stays away */ }
}

if (typeof document !== "undefined") run();
