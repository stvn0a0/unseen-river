import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { readFileSync } from "node:fs";
import { afterEach, test } from "node:test";
import { SOURCE, isRecord } from "../worker/record.js";
import { totals } from "../worker/totals.js";

const HOME = "https://river.stvn0a0.dev";
const worker = totals(["p"]);
const good = { began: "2026-12-30", day: "2027-01-02", days: 4, cameras: 95, pairs: 9000, model: 0.72, season: 0.55, lost: 0,
  today: { cameras: 92, pairs: 2300, model: 0.7, season: 0.5 }, missing: { "no photo": 8, "no reading": 5 } };
const realFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = realFetch; });

function setup() {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(readFileSync(new URL("../worker/schema.sql", import.meta.url), "utf8"));
  const prepare = (sql, values = []) => ({
    bind: (...given) => prepare(sql, given), run: async () => sqlite.prepare(sql).run(...values),
    all: async () => ({ results: sqlite.prepare(sql).all(...values) }),
  });
  return { DB: { prepare }, ASSETS: {}, sqlite };
}

const github = (answer) => { globalThis.fetch = async (url) => { assert.equal(String(url), SOURCE); return answer(); }; };
const ask = (env, method = "GET") => worker.fetch(new Request(`${HOME}/api/record`, { method }), env);

test("the record comes from the project's public branch", async () => {
  github(() => Response.json(good));
  const reply = await ask(setup());
  assert.equal(reply.status, 200);
  assert.deepEqual(await reply.json(), good);
  assert.match(reply.headers.get("cache-control"), /max-age=600/);
  assert.equal(SOURCE, "https://raw.githubusercontent.com/stvn0a0/unseen-river/record/latest.json");
});

test("when GitHub doesn't answer, the last good copy is shown", async () => {
  const env = setup();
  github(() => Response.json(good));
  await ask(env);
  for (const trouble of [() => new Response("busy", { status: 429 }), () => { throw new Error("no answer"); },
    () => new Response("<html>"), () => Response.json({ ...good, model: "72" }), () => new Response("x".repeat(30_000))]) {
    github(trouble);
    assert.deepEqual(await (await ask(env)).json(), good);
  }
});

test("without any copy there is a plain 503", async () => {
  github(() => { throw new Error("secret detail"); });
  const reply = await ask(setup());
  assert.equal(reply.status, 503);
  assert.equal(await reply.text(), "");
});

test("a broken database doesn't hide the record that GitHub gives", async () => {
  const env = setup();
  env.DB.prepare = () => { throw new Error("no such table: copies"); };
  github(() => Response.json(good));
  const reply = await ask(env);
  assert.equal(reply.status, 200);
  assert.deepEqual(await reply.json(), good);
  github(() => { throw new Error("no answer"); });
  assert.equal((await ask(env)).status, 503);
});

test("the copy is written only when it changes", async () => {
  const env = setup();
  let writes = 0;
  const { prepare } = env.DB;
  env.DB.prepare = (sql) => { if (sql.startsWith("INSERT")) writes++; return prepare(sql); };
  for (const record of [good, good, { ...good, day: "2027-01-03" }]) {
    github(() => Response.json(record));
    await ask(env);
  }
  assert.equal(writes, 2);
});

test("only GET reads the record", async () => {
  github(() => Response.json(good));
  for (const method of ["POST", "PUT", "DELETE"]) assert.equal((await ask(setup(), method)).status, 405);
});

test("only a real record is one", () => {
  assert.ok(isRecord(good));
  assert.ok(isRecord({ ...good, pairs: 0, model: null, season: null }));
  for (const change of [{ day: "yesterday" }, { began: 5 }, { days: "4" }, { model: 1.2 }, { model: null }, { missing: [] },
    { missing: { "<b>": "x" } }, { cameras: -1 }, { lost: undefined }, { lost: -2 }, { day: "2027-02-30" }, { began: "2026-13-01" }]) assert.equal(isRecord({ ...good, ...change }), false, JSON.stringify(change));
  for (const other of [null, 7, [], "x", {}]) assert.equal(isRecord(other), false);
});
