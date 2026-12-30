// Counts the guesses of the game: totals per pair, and nothing about the visitor.
//
// POST /api/guess {"pair": id, "choice": "A" | "B" | "?"}   answers 204
// GET  /api/totals                                          answers {id: {a, b, unsure}}

import { readRecord } from "./record.js";

const COLUMNS = new Map([["A", "a"], ["B", "b"], ["?", "unsure"]]);
const LARGEST = 200; // bytes of a guess
/** Guesses counted per day, so that a flood can't use up the database's daily limit. A guess writes two rows. */
export const DAILY = 20_000;

const refuse = (status) => new Response(null, { status });

/** The request's body as text, or null if it is too long. The length it claims isn't trusted. */
async function shortText(request) {
  const parts = [];
  let size = 0;
  for await (const part of request.body ?? []) {
    size += part.length;
    if (size > LARGEST) return null;
    parts.push(part);
  }
  return new TextDecoder().decode(await new Blob(parts).arrayBuffer());
}

function parsed(text) {
  try { return JSON.parse(text) ?? {}; } catch { return {}; }
}

async function count(request, env, pairs) {
  if (request.method !== "POST") return refuse(405);
  if (request.headers.get("origin") !== new URL(request.url).origin) return refuse(403);
  const text = await shortText(request);
  if (text === null) return refuse(413);
  const { pair, choice } = parsed(text);
  const column = COLUMNS.get(choice);
  if (!column || typeof pair !== "string" || !pairs.has(pair)) return refuse(400);
  const day = new Date().toISOString().slice(0, 10);
  const { results: [today] } = await env.DB.prepare("SELECT guesses FROM days WHERE day = ?").bind(day).all();
  if ((today?.guesses ?? 0) >= DAILY) return refuse(429);
  await env.DB.batch([
    env.DB.prepare("INSERT INTO days (day, guesses) VALUES (?, 1) ON CONFLICT (day) DO UPDATE SET guesses = guesses + 1").bind(day),
    // the column's name comes from the list above, never from the visitor
    env.DB.prepare(`INSERT INTO totals (pair, ${column}) VALUES (?, 1) ON CONFLICT (pair) DO UPDATE SET ${column} = ${column} + 1`).bind(pair),
  ]);
  return refuse(204);
}

async function read(request, env) {
  if (request.method !== "GET") return refuse(405);
  const cache = globalThis.caches?.default;
  const key = new Request(new URL("/api/totals", request.url)); // without what a visitor may have added
  const kept = await cache?.match(key);
  if (kept) return kept;
  const { results } = await env.DB.prepare("SELECT pair, a, b, unsure FROM totals").all();
  const reply = Response.json(Object.fromEntries(results.map(({ pair, a, b, unsure }) => [pair, { a, b, unsure }])),
    { headers: { "cache-control": "public, max-age=60", "x-content-type-options": "nosniff" } });
  await cache?.put(key, reply.clone());
  return reply;
}

export function totals(ids) {
  const pairs = new Set(ids);
  return {
    async fetch(request, env) {
      const { pathname } = new URL(request.url);
      if (!pathname.startsWith("/api/")) return env.ASSETS.fetch(request);
      try {
        if (pathname === "/api/guess") return await count(request, env, pairs);
        if (pathname === "/api/totals") return await read(request, env);
        if (pathname === "/api/record") return await readRecord(request, env);
        return refuse(404);
      } catch (error) {
        console.error(error);
        return refuse(503);
      }
    },
  };
}
