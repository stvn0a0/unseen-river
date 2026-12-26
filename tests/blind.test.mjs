import assert from "node:assert/strict";
import { test } from "node:test";
import { answer, blank, fileText, isDone, mark, next, restore, undo } from "../play/blind.js";

const ids = ["p1", "p2", "p3"];

test("part two stays closed until the last answer", () => {
  let state = blank();
  for (const [n, id] of ids.entries()) {
    assert.equal(isDone(state, ids), false);
    assert.equal(next(state, ids), n);
    assert.throws(() => mark(state, ids, id, "face"));
    assert.throws(() => fileText(state, ids));
    state = answer(state, ids, id, "A");
  }
  assert.equal(isDone(state, ids), true);
  assert.deepEqual(mark(state, ids, "p2", "face").remove, { p2: "face" });
});

test("only the pair on the screen can be answered, so a double tap counts once", () => {
  const once = answer(blank(), ids, "p1", "B");
  assert.deepEqual(answer(once, ids, "p1", "A"), once);
  assert.deepEqual(answer(once, ids, "p3", "A"), once);
  assert.throws(() => answer(once, ids, "p2", "yes"));
});

test("the last answer can be taken back", () => {
  const two = answer(answer(blank(), ids, "p1", "B"), ids, "p2", "?");
  assert.deepEqual(undo(two, ids).answers, { p1: "B" });
  assert.deepEqual(undo(blank(), ids), blank());
});

test("a reload keeps the answers", () => {
  const state = answer(blank(), ids, "p1", "?");
  assert.deepEqual(restore(JSON.stringify(state), ids), state);
});

test("a damaged or foreign save starts afresh", () => {
  for (const saved of [null, "", "{", "[]", '{"answers":{"other":"A"},"remove":{}}', '{"answers":{"p2":"A"},"remove":{}}',
    '{"answers":{"p1":"x"},"remove":{}}'])
    assert.deepEqual(restore(saved, ids), blank());
});

test("a mark can be changed and taken away", () => {
  let state = ids.reduce((so, id) => answer(so, ids, id, "A"), blank());
  state = mark(mark(state, ids, "p1", "plate"), ids, "p1", "view");
  assert.deepEqual(state.remove, { p1: "view" });
  assert.deepEqual(mark(state, ids, "p1", null).remove, {});
  assert.throws(() => mark(state, ids, "p1", "ugly"));
});

test("the saved file has every answer and every removal", () => {
  let state = answer(answer(answer(blank(), ids, "p1", "A"), ids, "p2", "?"), ids, "p3", "B");
  state = mark(state, ids, "p3", "other");
  assert.deepEqual(JSON.parse(fileText(state, ids)), { answers: { p1: "A", p2: "?", p3: "B" }, remove: { p3: "other" } });
});
