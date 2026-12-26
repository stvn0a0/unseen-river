import assert from "node:assert/strict";
import { test } from "node:test";
import { advance, begin, blank, dateWords, gaugeTop, guess, isAnswered, isFinished, newRound, othersLine, restore, score, sureness } from "../site/game.js";

const ids = Array.from({ length: 24 }, (_, n) => `p${n}`);
// a small seeded generator, so that a failure can be repeated
const seeded = (seed) => () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;

test("ten per round, and no repeat until all are seen", () => {
  let state = begin(blank(), ids, "p7", seeded(5));
  const shown = [...state.round];
  assert.equal(state.round.length, 10);
  state = begin(state, ids, "p7", seeded(6));
  shown.push(...state.round);
  assert.equal(new Set(shown).size, 20);
  state = begin(state, ids, "p7", seeded(7)); // only 4 are left, so 6 come again
  assert.equal(new Set(state.round).size, 10);
  assert.equal(new Set([...shown, ...state.round]).size, 24);
});

test("the first round starts with the opening pair, a later one doesn't have to", () => {
  for (let seed = 1; seed < 20; seed++) {
    const first = begin(blank(), ids, "p7", seeded(seed));
    assert.equal(first.round[0], "p7");
    assert.equal(new Set(first.round).size, 10);
    assert.ok(!begin(first, ids, "p7", seeded(seed)).round.includes("p7"));
  }
});

test("a game with few pairs shows each once a round", () => {
  assert.deepEqual([...newRound(["x", "y"], [], seeded(1), "y")].sort(), ["x", "y"]);
});

test("only the pair on the screen can be guessed, and only once", () => {
  const start = begin(blank(), ids, "p7", seeded(5));
  const once = guess(start, "p7", "A");
  assert.deepEqual(once.choices, { p7: "A" });
  assert.deepEqual(guess(once, "p7", "B"), once);
  assert.deepEqual(guess(start, start.round[1], "A"), start);
  assert.throws(() => guess(start, "p7", "yes"));
});

test("the next pair comes only after a guess", () => {
  const start = begin(blank(), ids, "p7", seeded(5));
  assert.equal(isAnswered(start), false);
  assert.deepEqual(advance(start), start);
  const second = advance(guess(start, "p7", "?"));
  assert.equal(second.at, 1);
  assert.equal(isAnswered(second), false);
});

test("a round is finished after its last pair", () => {
  let state = begin(blank(), ids, "p7", seeded(5));
  assert.equal(isFinished(blank()), false);
  for (const id of state.round) {
    assert.equal(isFinished(state), false);
    state = advance(guess(state, id, "A"));
  }
  assert.equal(isFinished(state), true);
  assert.deepEqual(advance(state), state);
});

test("can't tell counts as neither right nor wrong", () => {
  const pair = (higher, model) => ({ higher, model });
  assert.deepEqual(score([]), { you: 0, model: 0, unsure: 0, of: 0 });
  assert.deepEqual(score([
    { ...pair("A", "A"), choice: "A" }, { ...pair("B", "A"), choice: "B" }, { ...pair("B", "B"), choice: "?" },
    { ...pair("A", "B"), choice: "B" },
  ]), { you: 2, model: 2, unsure: 1, of: 4 });
});

test("a saved game goes on, and a damaged one starts afresh", () => {
  const state = advance(guess(begin(blank(), ids, "p7", seeded(5)), "p7", "B"));
  assert.deepEqual(restore(JSON.stringify(state), ids), state);
  const wrong = [null, "", "{", "[]", "{}", JSON.stringify({ ...state, at: 11 }), JSON.stringify({ ...state, at: 3 }),
    JSON.stringify({ ...state, round: ["gone"] }), JSON.stringify({ ...state, choices: { p7: "x" } }),
    JSON.stringify({ ...state, seen: ["gone"] })];
  for (const saved of wrong) assert.deepEqual(restore(saved, ids), blank(), saved);
});

test("the gauge is tall enough for the gap, and not much taller", () => {
  assert.deepEqual([1, 1.6, 2.4, 4.2, 9, 12, 21.3, 40].map(gaugeTop), [2, 2, 3, 5, 12, 15, 25, 50]);
});

test("a date is written out, whatever the visitor's time zone", () => {
  assert.equal(dateWords("2026-03-01"), "March 1, 2026");
});

test("no answer is called fully certain", () => {
  assert.deepEqual([0.51, 0.934, 0.99, 1].map(sureness), ["51%", "93%", "99%", "over 99%"]);
});

test("visitors' guesses are told of only once there are 20", () => {
  assert.equal(othersLine(undefined, "A"), null);
  assert.equal(othersLine({ a: 15, b: 3, unsure: 1 }, "A"), null);
  assert.equal(othersLine({ a: 15, b: 3, unsure: 2 }, "A"), "Of 20 guesses by visitors, 75% were right and 10% were \"can't tell\".");
  assert.equal(othersLine({ a: 15, b: 3, unsure: 2 }, "B"), "Of 20 guesses by visitors, 15% were right and 10% were \"can't tell\".");
  assert.equal(othersLine({ a: 900, b: 334, unsure: 0 }, "A"), "Of 1,234 guesses by visitors, 73% were right and 0% were \"can't tell\".");
});

test("odd totals are no totals", () => {
  for (const total of [null, 7, "x", {}, { a: "15", b: 3, unsure: 9 }, { a: 1e9, b: -1, unsure: 0 }])
    assert.equal(othersLine(total, "A"), null);
});
