// The live record, from the project's public branch `record`, which GitHub's daily job adds to.
//
// GET /api/record   answers latest.json, or the last good copy of it if GitHub doesn't answer

export const SOURCE = "https://raw.githubusercontent.com/stvn0a0/unseen-river/record/latest.json";
const PATIENCE = 4000; // ms for GitHub to answer
const LARGEST = 20_000; // characters

const isCount = (value) => Number.isInteger(value) && value >= 0;
function isDay(value) {
  if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const midnight = new Date(`${value}T00:00:00Z`); // February 30 becomes March 2 or no date at all
  return !Number.isNaN(midnight.getTime()) && midnight.toISOString().startsWith(value);
}
const isShare = (value) => Number.isFinite(value) && value >= 0 && value <= 1;

export function isRecord(value) {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return false;
  const { began, day, days, lost, cameras, pairs, model, season, missing } = value;
  return isDay(began) && isDay(day) && [days, lost, cameras, pairs].every(isCount)
    && [model, season].every((share) => (pairs === 0 ? share === null : isShare(share)))
    && missing !== null && typeof missing === "object" && !Array.isArray(missing)
    && Object.entries(missing).every(([reason, count]) => /^[a-z ]{1,30}$/.test(reason) && isCount(count));
}

async function fromGitHub() {
  try {
    const reply = await fetch(SOURCE, { signal: AbortSignal.timeout(PATIENCE) });
    const text = await reply.text();
    return reply.ok && text.length <= LARGEST && isRecord(JSON.parse(text)) ? JSON.stringify(JSON.parse(text)) : null;
  } catch {
    return null;
  }
}

/** What to show: the new record, which is kept as the last good copy, or that copy. Null if there is neither. */
async function newOrKept(fresh, env) {
  try {
    const { results: [copy] } = await env.DB.prepare("SELECT body FROM copies WHERE name = 'record'").all();
    if (fresh && fresh !== copy?.body)
      await env.DB.prepare("INSERT INTO copies (name, body) VALUES ('record', ?) ON CONFLICT (name) DO UPDATE SET body = excluded.body")
        .bind(fresh).run();
    return fresh ?? copy?.body ?? null;
  } catch (error) { // the copy is only there for when GitHub fails
    console.error(error);
    return fresh;
  }
}

export async function readRecord(request, env) {
  if (request.method !== "GET") return new Response(null, { status: 405 });
  const cache = globalThis.caches?.default;
  const key = new Request(new URL("/api/record", request.url));
  const kept = await cache?.match(key);
  if (kept) return kept;
  const body = await newOrKept(await fromGitHub(), env);
  if (!body) return new Response(null, { status: 503 });
  const reply = new Response(body, { headers: {
    "content-type": "application/json", "cache-control": "public, max-age=600", "x-content-type-options": "nosniff",
  } });
  await cache?.put(key, reply.clone());
  return reply;
}
