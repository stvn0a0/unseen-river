import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { DAILY, totals } from "../worker/totals.js";

const HOME = "https://river.stvn0a0.dev";
const [ID, OTHER] = ["pair-one", "pair-two"];
const worker = totals([ID, OTHER]);

/** Enough of Cloudflare's D1 for the Worker, on a real SQLite database. */
function database() {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(readFileSync(new URL("../worker/schema.sql", import.meta.url), "utf8"));
  const prepare = (sql, values = []) => ({
    bind: (...given) => prepare(sql, given),
    run: async () => sqlite.prepare(sql).run(...values),
    all: async () => ({ results: sqlite.prepare(sql).all(...values) }),
  });
  return { prepare, sqlite, batch: (all) => Promise.all(all.map((one) => one.run())) };
}

const setup = (more = {}) => ({ DB: database(), ASSETS: { fetch: async () => new Response("the page") }, ...more });
const rows = (env) => env.DB.sqlite.prepare("SELECT * FROM totals ORDER BY pair").all().map((row) => ({ ...row }));

function post(env, body, { origin = HOME, method = "POST", ...headers } = {}) {
  const request = new Request(`${HOME}/api/guess`, {
    method, body: method === "GET" ? undefined : typeof body === "string" ? body : JSON.stringify(body),
    headers: { "content-type": "application/json", ...(origin ? { origin } : {}), "cf-connecting-ip": "203.0.113.9", ...headers },
  });
  return worker.fetch(request, env);
}

test("a guess adds one to the right total", async () => {
  const env = setup();
  for (const choice of ["A", "A", "B", "?"]) assert.equal((await post(env, { pair: ID, choice })).status, 204);
  await post(env, { pair: OTHER, choice: "B" });
  assert.deepEqual(rows(env), [{ pair: ID, a: 2, b: 1, unsure: 1 }, { pair: OTHER, a: 0, b: 1, unsure: 0 }]);
});

test("an unknown pair or choice is refused, and writes nothing", async () => {
  const env = setup();
  for (const body of [{ pair: "nope", choice: "A" }, { pair: ID, choice: "C" }, { pair: ID }, {}, [], "null", "{", "", '"A"',
    { pair: [ID], choice: "A" }, { pair: "toString", choice: "A" }, { pair: ID, choice: "constructor" }])
    assert.equal((await post(env, body)).status, 400, JSON.stringify(body));
  assert.deepEqual(rows(env), []);
});

test("a guess from another site is refused", async () => {
  const env = setup();
  for (const origin of ["https://example.com", "https://river.stvn0a0.dev.example.com", "null", null])
    assert.equal((await post(env, { pair: ID, choice: "A" }, { origin })).status, 403, String(origin));
  assert.deepEqual(rows(env), []);
});

test("a body over 200 bytes is refused, whatever length it claims", async () => {
  const env = setup();
  const long = { pair: ID, choice: "A", more: "x".repeat(300) };
  assert.equal((await post(env, long)).status, 413);
  assert.equal((await post(env, long, { "content-length": "10" })).status, 413);
  assert.deepEqual(rows(env), []);
});

test("only POST makes a guess", async () => {
  for (const method of ["GET", "PUT", "DELETE"]) assert.equal((await post(setup(), {}, { method })).status, 405);
});

test("nothing about the visitor is stored", async () => {
  const env = setup();
  await post(env, { pair: ID, choice: "A", name: "Ann" }, { "user-agent": "Secret/1.0", cookie: "id=7" });
  const tables = env.DB.sqlite.prepare("SELECT name FROM sqlite_master WHERE type = 'table'").all().map((row) => row.name);
  assert.deepEqual(tables.sort(), ["copies", "days", "totals"]); // copies has the live record, from GitHub
  assert.deepEqual(rows(env), [{ pair: ID, a: 1, b: 0, unsure: 0 }]);
  const [day] = env.DB.sqlite.prepare("SELECT * FROM days").all();
  assert.deepEqual({ ...day }, { day: new Date().toISOString().slice(0, 10), guesses: 1 });
});

test("the totals can be read, and are kept for a minute", async () => {
  const env = setup();
  await post(env, { pair: ID, choice: "B" });
  const reply = await worker.fetch(new Request(`${HOME}/api/totals`), env);
  assert.equal(reply.status, 200);
  assert.match(reply.headers.get("cache-control"), /max-age=60/);
  assert.deepEqual(await reply.json(), { [ID]: { a: 0, b: 1, unsure: 0 } });
});

test("the day's guesses stop well before the database's daily limit", async () => {
  assert.ok(DAILY * 2 <= 50_000); // each guess writes two rows
  const env = setup();
  await post(env, { pair: ID, choice: "A" });
  env.DB.sqlite.prepare("UPDATE days SET guesses = ?").run(DAILY - 1);
  assert.equal((await post(env, { pair: ID, choice: "A" })).status, 204);
  assert.equal((await post(env, { pair: ID, choice: "A" })).status, 429);
  assert.deepEqual(rows(env), [{ pair: ID, a: 2, b: 0, unsure: 0 }]);
  env.DB.sqlite.prepare("UPDATE days SET day = '2020-01-01'").run(); // the next day it goes on
  assert.equal((await post(env, { pair: ID, choice: "A" })).status, 204);
});

test("the totals are read from the database once a minute at most", async () => {
  const kept = new Map();
  globalThis.caches = { default: {
    match: async (request) => kept.get(request.url)?.clone(), put: async (request, reply) => void kept.set(request.url, reply),
  } };
  try {
    const env = setup();
    let reads = 0;
    const { prepare } = env.DB;
    env.DB.prepare = (sql) => { reads++; return prepare(sql); };
    for (let n = 0; n < 5; n++) await (await worker.fetch(new Request(`${HOME}/api/totals?try=${n}`), env)).json();
    assert.equal(reads, 1);
  } finally {
    delete globalThis.caches;
  }
});

test("a broken database gives a plain 503", async () => {
  const env = setup({ DB: { prepare: () => { throw new Error("secret detail"); }, batch: () => {} } });
  const [guess, totals] = [await post(env, { pair: ID, choice: "A" }), await worker.fetch(new Request(`${HOME}/api/totals`), env)];
  for (const reply of [guess, totals]) {
    assert.equal(reply.status, 503);
    assert.doesNotMatch(await reply.text(), /secret/);
  }
});

test("another address under /api is not found, and everything else is the page", async () => {
  assert.equal((await worker.fetch(new Request(`${HOME}/api/other`), setup())).status, 404);
  assert.equal(await (await worker.fetch(new Request(`${HOME}/`), setup())).text(), "the page");
});
