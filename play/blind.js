// The page I play before anyone sees the answers. Part one: which photo shows
// higher water? Part two, once all are answered: which pairs have to go?
// The functions up to "The page" change nothing: they give back a new state.

const CHOICES = ["A", "B", "?"];
const PAUSE = 400; // ms after new photos in which a click is the second half of a double click
const REASONS = { face: "Face", plate: "License plate", view: "Useless view", other: "Other" };

export const blank = () => ({ answers: {}, remove: {} });

/** The position of the first pair without an answer, or the number of pairs. */
export const next = (state, ids) => {
  const place = ids.findIndex((id) => !(id in state.answers));
  return place < 0 ? ids.length : place;
};

export const isDone = (state, ids) => next(state, ids) === ids.length;

/** Answers the pair on the screen. An answer to any other pair is a second tap, and is ignored. */
export function answer(state, ids, id, choice) {
  if (!CHOICES.includes(choice)) throw new Error(`no such answer: ${choice}`);
  if (ids[next(state, ids)] !== id) return state;
  return { ...state, answers: { ...state.answers, [id]: choice } };
}

export function undo(state, ids) {
  const last = ids[next(state, ids) - 1];
  const { [last]: _, ...answers } = state.answers;
  return { ...state, answers };
}

function onlyWhenDone(state, ids) {
  if (!isDone(state, ids)) throw new Error("every pair needs an answer first");
}

/** Marks a pair for removal, or with null takes the mark away. */
export function mark(state, ids, id, reason) {
  onlyWhenDone(state, ids);
  if (reason !== null && !(reason in REASONS)) throw new Error(`no such reason: ${reason}`);
  const { [id]: _, ...remove } = state.remove;
  return { ...state, remove: reason === null ? remove : { ...remove, [id]: reason } };
}

export function fileText(state, ids) {
  onlyWhenDone(state, ids);
  return JSON.stringify({ answers: state.answers, remove: state.remove }, null, 1);
}

/** The saved state, or a blank one if it is damaged or from other pairs. */
export function restore(saved, ids) {
  try {
    const { answers, remove } = JSON.parse(saved);
    const answered = Object.keys(answers).length;
    const fits = ids.slice(0, answered).every((id) => CHOICES.includes(answers[id]))
      && Object.entries(remove).every(([id, reason]) => ids.includes(id) && reason in REASONS);
    return fits ? { answers, remove } : blank();
  } catch {
    return blank();
  }
}

// The page

function run() {
  const pairs = JSON.parse(document.getElementById("pairs").textContent);
  const ids = pairs.map((pair) => pair.id);
  const key = `play-the-pairs-${ids[0]}`;
  const at = (id) => document.getElementById(id);
  const stored = (() => { try { return localStorage.getItem(key); } catch { return null; } })();
  let state = restore(stored, ids);
  let ready = false; // both photos are on the screen

  function keep(changed) {
    state = changed;
    try {
      localStorage.setItem(key, JSON.stringify(state));
    } catch {
      at("warning").hidden = false;
    }
  }

  async function show() {
    const place = next(state, ids);
    at("part-one").hidden = place === ids.length;
    at("part-two").hidden = place < ids.length;
    if (place === ids.length) return list();
    ready = false;
    const pair = pairs[place];
    at("count").textContent = `Pair ${place + 1} of ${ids.length}`;
    at("days").textContent = `Same camera, ${pair.days} ${pair.days === 1 ? "day" : "days"} apart.`;
    at("undo").disabled = place === 0;
    at("bar").value = place;
    at("bar").max = ids.length;
    at("photo-a").src = pair.a;
    at("photo-b").src = pair.b;
    await Promise.all([at("photo-a").decode(), at("photo-b").decode()]).catch(() => {});
    await new Promise((over) => { setTimeout(over, PAUSE); });
    ready = place === next(state, ids);
  }

  function choose(choice) {
    if (!ready || isDone(state, ids)) return;
    keep(answer(state, ids, ids[next(state, ids)], choice));
    show();
  }

  function back() {
    if (next(state, ids) === 0) return;
    keep(undo(state, ids));
    show();
  }

  function list() {
    at("marks").replaceChildren(...pairs.map((pair, place) => {
      const row = at("row").content.cloneNode(true).firstElementChild;
      row.querySelector("h3").textContent = `Pair ${place + 1}`;
      const [first, second] = row.querySelectorAll("img");
      first.src = pair.original_a;
      second.src = pair.original_b;
      const buttons = [["Fine", null], ...Object.entries(REASONS).map(([reason, words]) => [words, reason])]
        .map(([words, reason]) => {
          const button = document.createElement("button");
          button.textContent = words;
          button.onclick = () => { keep(mark(state, ids, pair.id, reason)); at("saved").hidden = true; paint(); };
          return [button, reason];
        });
      const paint = () => {
        for (const [button, reason] of buttons)
          button.setAttribute("aria-pressed", String((state.remove[pair.id] ?? null) === reason));
        row.classList.toggle("goes", pair.id in state.remove);
        const gone = Object.keys(state.remove).length;
        at("gone").textContent = gone === 1 ? "1 pair marked for removal" : `${gone} pairs marked for removal`;
      };
      row.querySelector(".choices").append(...buttons.map(([button]) => button));
      paint();
      return row;
    }));
  }

  function save() {
    const link = document.createElement("a"), text = fileText(state, ids);
    at("copy").value = text;
    link.href = URL.createObjectURL(new Blob([text], { type: "application/json" }));
    link.download = "river-answers.json";
    link.click();
    at("saved").hidden = false;
  }

  for (const [id, choice] of [["a", "A"], ["b", "B"], ["cannot", "?"]]) at(id).onclick = () => choose(choice);
  at("photo-a").onclick = () => choose("A");
  at("photo-b").onclick = () => choose("B");
  at("undo").onclick = at("undo-last").onclick = back;
  at("save").onclick = save;
  document.addEventListener("keydown", (event) => {
    if (event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
    const choice = { a: "A", b: "B", c: "?" }[event.key.toLowerCase()];
    if (choice) choose(choice);
    if (event.key.toLowerCase() === "z" && !isDone(state, ids)) back();
  });
  show();
}

if (typeof document !== "undefined") run();
