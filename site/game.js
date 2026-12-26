// The game: which of two photos from one river camera shows higher water?
// The functions up to "The page" change nothing: they give back a new state.
// A state is { round: ids, at: position in the round, choices: {id: "A" | "B" | "?"}, seen: ids }.

const PER_ROUND = 10;
const CHOICES = ["A", "B", "?"];
const PAUSE = 400; // ms after a tap in which another one is the second half of a double tap

export const blank = () => ({ round: [], at: 0, choices: {}, seen: [] });

function shuffled(items, random) {
  const mixed = [...items];
  for (let last = mixed.length - 1; last > 0; last--) {
    const other = Math.floor(random() * (last + 1));
    [mixed[last], mixed[other]] = [mixed[other], mixed[last]];
  }
  return mixed;
}

/** The ids of a new round: unseen pairs first, and the opening pair before all others. */
export function newRound(ids, seen, random, opening) {
  const fresh = shuffled(ids.filter((id) => !seen.includes(id)), random);
  const again = shuffled(ids.filter((id) => seen.includes(id)), random);
  const order = [...fresh, ...again];
  if (fresh.includes(opening)) order.unshift(...order.splice(order.indexOf(opening), 1));
  return order.slice(0, PER_ROUND);
}

export function begin(state, ids, opening, random = Math.random) {
  const round = newRound(ids, state.seen, random, opening);
  const seen = ids.filter((id) => state.seen.includes(id) || round.includes(id));
  return { round, at: 0, choices: {}, seen: seen.length === ids.length ? [] : seen };
}

export const isAnswered = (state) => state.round[state.at] in state.choices;
export const isFinished = (state) => state.round.length > 0 && state.at === state.round.length;

/** Records a guess for the pair on the screen. A second guess, or one for another pair, is ignored. */
export function guess(state, id, choice) {
  if (!CHOICES.includes(choice)) throw new Error(`no such guess: ${choice}`);
  if (state.round[state.at] !== id || isAnswered(state)) return state;
  return { ...state, choices: { ...state.choices, [id]: choice } };
}

export const advance = (state) => (isAnswered(state) ? { ...state, at: state.at + 1 } : state);

/** Counts guesses, each a pair with the visitor's choice. "Can't tell" is neither right nor wrong. */
export function score(guesses) {
  const count = (fits) => guesses.filter(fits).length;
  return {
    you: count((pair) => pair.choice === pair.higher), model: count((pair) => pair.model === pair.higher),
    unsure: count((pair) => pair.choice === "?"), of: guesses.length,
  };
}

/** The saved game, or a blank one if it is damaged or its pairs are gone. */
export function restore(saved, ids) {
  try {
    const { round, at, choices, seen } = JSON.parse(saved);
    const answered = Object.keys(choices).length;
    const fits = round.length > 0 && [...round, ...seen].every((id) => ids.includes(id))
      && round.slice(0, answered).every((id) => CHOICES.includes(choices[id]))
      && (at === answered || at === answered - 1);
    return fits ? { round, at, choices, seen } : blank();
  } catch {
    return blank();
  }
}

/** The height of the gauge in feet, for a gap that should fill most of it. */
export const gaugeTop = (gap) => [2, 3, 5, 8, 12, 15, 25].find((top) => gap <= top * 0.86) ?? Math.ceil(gap / 10 / 0.86) * 10;

export const sureness = (confidence) => (confidence >= 0.995 ? "over 99%" : `${Math.round(confidence * 100)}%`);

const FEWEST = 20; // visitors, before their share is shown

/** How visitors did on a pair, or null if there are too few or the totals are odd. */
export function othersLine(total, higher) {
  const counts = [total?.a, total?.b, total?.unsure];
  if (!counts.every((count) => Number.isInteger(count) && count >= 0)) return null;
  const all = counts[0] + counts[1] + counts[2];
  if (all < FEWEST) return null;
  const share = (count) => `${Math.round((100 * count) / all)}%`;
  return `Of ${all.toLocaleString("en-US")} guesses by visitors, ${share(higher === "A" ? counts[0] : counts[1])} were `
    + `right and ${share(counts[2])} were "can't tell".`;
}

export const dateWords = (date) => new Date(`${date}T12:00:00Z`)
  .toLocaleDateString("en-US", { year: "numeric", month: "long", day: "numeric", timeZone: "UTC" });

// The page

const SIGNS = { right: ["✓", "right", "good"], wrong: ["✗", "wrong", "bad"], unsure: ["?", "can't tell", "quiet"] };

function drawn(name, attributes, words) {
  const part = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) part.setAttribute(key, value);
  if (words !== undefined) part.textContent = words;
  return part;
}

/**
 * Draws the staff gauge. Before the guess it has marks but no numbers. After it,
 * zero is the lower photo's water, and the water rises to the higher one's.
 */
function drawGauge(place, pair) {
  const width = place.clientWidth, height = place.clientHeight;
  const top = pair ? gaugeTop(pair.gap_ft) : 5;
  const zero = height * 0.88, foot = (height * 0.84) / top;
  const y = (feet) => zero - feet * foot;
  const svg = drawn("svg", { width, height, viewBox: `0 0 ${width} ${height}` });
  if (pair) {
    svg.append(drawn("rect", { class: "still", x: 0, y: zero, width, height: height - zero }));
    svg.append(drawn("rect", { class: "rise", x: 0, y: y(pair.gap_ft), width, height: zero - y(pair.gap_ft) }));
  }
  const parts = foot > 60 ? 10 : foot > 24 ? 5 : foot > 14 ? 2 : 1; // marks per foot
  const every = foot > 26 ? 1 : 5; // feet per number
  const tab = width > 80 ? 26 : 18; // the size of a letter's plate
  const covered = (at) => pair && width <= 80 && [0, pair.gap_ft].some((feet) => Math.abs(y(feet) - at) < tab);
  for (let mark = 0; mark <= top * parts; mark++) {
    const whole = mark % parts === 0;
    const long = whole ? 0.42 : parts === 10 && mark % 5 === 0 ? 0.3 : 0.2;
    const at = Math.round(y(mark / parts)) + 0.5;
    svg.append(drawn("line", { class: "tick", x1: 0, x2: width * long, y1: at, y2: at }));
    if (pair && whole && mark > 0 && (mark / parts) % every === 0 && !covered(at))
      svg.append(drawn("text", { class: "foot", x: width * 0.47, y: at + 6, "font-size": width > 80 ? 20 : 15 }, mark / parts));
  }
  if (pair) {
    const size = tab;
    for (const [letter, feet] of [[pair.higher, pair.gap_ft], [pair.higher === "A" ? "B" : "A", 0]]) {
      svg.append(drawn("line", { class: "level", x1: 0, x2: width, y1: y(feet), y2: y(feet) }));
      svg.append(drawn("rect", { class: "tab", x: width - size, y: y(feet) - size / 2, width: size, height: size }));
      svg.append(drawn("text", { class: "letter", x: width - size / 2, y: y(feet) + size * 0.27, "font-size": size * 0.72, "text-anchor": "middle" }, letter));
    }
  }
  place.replaceChildren(svg);
}

function run() {
  const at = (id) => document.getElementById(id);
  const buttons = [["a", "A"], ["cannot", "?"], ["b", "B"]];
  const key = "unseen-river";
  let game, byId, ids;
  let state = blank();
  let others = {}; // the visitors' totals by pair, if the counter answers
  let tapped = -PAUSE; // when the last tap that counted came
  let loading = 0; // counts loads, so that a late photo of an earlier pair is ignored

  /** The second half of a double tap: the page has moved on, and another button may lie under the finger.
   * The keyboard's clicks have no detail, and don't slip like this. */
  function slipped(event) {
    if (event.detail === 0) return false;
    if (event.timeStamp - tapped < PAUSE) return true;
    tapped = event.timeStamp;
    return false;
  }

  const now = () => byId[state.round[state.at]];

  function keep(changed) {
    state = changed;
    try { localStorage.setItem(key, JSON.stringify(state)); } catch { /* the game goes on, it just won't outlast a reload */ }
  }

  const address = (pair, side, kind = "") => `photos/${pair.id}-${side}${kind}.webp`;

  async function load(images) {
    for (const [image, source] of images) image.src = source;
    await Promise.all(images.map(([image]) => image.decode()));
  }

  function enable(on) {
    for (const [id, choice] of buttons) {
      at(id).disabled = !on;
      at(id).setAttribute("aria-pressed", String(!on && state.choices[state.round[state.at]] === choice));
    }
  }
  const sideBySide = () => [["a", at("photo-a")], ["b", at("photo-b")]];

  function sign(kind) {
    const [glyph, , color] = SIGNS[kind];
    const part = document.createElement("span");
    part.className = `sign ${color}`;
    part.textContent = glyph;
    return part;
  }

  function tally() {
    for (const [row, picked] of [["tally-you", (pair) => state.choices[pair.id]], ["tally-model", (pair) => pair.model]]) {
      const cells = state.round.map((id, place) => {
        const cell = document.createElement("td");
        if (place === state.at) cell.className = "now";
        if (id in state.choices) {
          const pair = byId[id], choice = picked(pair);
          const kind = choice === "?" ? "unsure" : choice === pair.higher ? "right" : "wrong";
          const word = document.createElement("span");
          word.className = "word";
          word.textContent = SIGNS[kind][1];
          cell.append(sign(kind), word);
        }
        return cell;
      });
      at(row).replaceChildren(at(row).firstElementChild, ...cells);
    }
  }

  function tell(pair) {
    const choice = state.choices[pair.id];
    const fact = `${pair.higher} was higher, by ${pair.gap_ft.toFixed(1)} feet.`;
    if (choice === "?") at("verdict").replaceChildren(fact);
    else if (choice === pair.higher) at("verdict").replaceChildren(sign("right"), ` Right. ${fact}`);
    else at("verdict").replaceChildren(sign("wrong"), ` No. ${fact}`);
    const hit = pair.model === pair.higher;
    at("model").replaceChildren(`The model said ${pair.model}. `, sign(hit ? "right" : "wrong"),
      ` ${hit ? "Right" : "Wrong"}, and it was ${pair.sure ? "sure" : "unsure"} (${sureness(pair.confidence)}).`);
    const visitors = othersLine(others[pair.id], pair.higher);
    at("others").hidden = visitors === null;
    at("others").textContent = visitors ?? "";
    at("where").textContent = `${pair.river}, ${pair.state}. Photo A: ${dateWords(pair.date_a)}. Photo B: ${dateWords(pair.date_b)}.`;
  }

  function showOriginals(pair) {
    for (const [side, image] of sideBySide()) {
      const original = new Image();
      original.src = address(pair, side, "-original");
      original.decode().then(() => {
        if (now() !== pair || !isAnswered(state)) return;
        image.src = original.src;
        image.alt = `Photo ${side.toUpperCase()}, ${dateWords(pair[`date_${side}`])}`;
      }).catch(() => {}); // the covered one stays
    }
  }

  function answered() {
    const pair = now();
    enable(false);
    tell(pair);
    tally();
    at("told").hidden = false;
    at("before-guess").hidden = true;
    drawGauge(at("gauge"), pair);
    showOriginals(pair);
    const following = byId[state.round[state.at + 1]];
    if (following) for (const side of ["a", "b"]) new Image().src = address(following, side);
  }

  function finish() {
    const points = score(state.round.map((id) => ({ ...byId[id], choice: state.choices[id] })));
    const passed = points.unsure ? ` You passed on ${points.unsure}.` : "";
    at("total").textContent = `You got ${points.you} of ${points.of} right.${passed} The model got ${points.model}.`;
    at("told").hidden = at("before-guess").hidden = true;
    at("end").hidden = false;
    tally();
    enable(false);
    at("more").focus({ preventScroll: true });
  }

  async function show() {
    if (isFinished(state)) return finish();
    const pair = now(), turn = ++loading;
    drawGauge(at("gauge"), null);
    at("told").hidden = at("end").hidden = at("trouble").hidden = true;
    at("before-guess").hidden = false;
    enable(false);
    tally();
    at("place").textContent = `Same camera, ${pair.days_apart} ${pair.days_apart === 1 ? "day" : "days"} apart. `
      + "The model never saw this camera in training. Gray boxes cover the dates.";
    const view = document.querySelector(".view");
    view.classList.add("waiting");
    try {
      await load(sideBySide().map(([side, image]) => {
        image.alt = `Photo ${side.toUpperCase()}`;
        return [image, address(pair, side)];
      }));
    } catch {
      if (turn === loading) at("trouble").hidden = false;
      return;
    }
    if (turn !== loading) return;
    view.classList.remove("waiting");
    if (isAnswered(state)) return answered();
    enable(true);
  }

  function choose(choice) {
    if (at("a").disabled) return;
    const pair = now().id;
    keep(guess(state, pair, choice));
    answered();
    // counted if the counter answers; the game doesn't wait for it, or mind if it doesn't
    fetch("api/guess", {
      method: "POST", keepalive: true, headers: { "content-type": "application/json" }, body: JSON.stringify({ pair, choice }),
    }).catch(() => {});
    at("next").focus({ preventScroll: true });
    at("told").scrollIntoView({ block: "nearest" });
  }

  function onward() {
    if (!isAnswered(state)) return;
    keep(advance(state));
    if (!isFinished(state)) at("question").focus();
    show();
  }

  function another() {
    keep(begin(state, ids, game.opening));
    at("question").focus();
    show();
  }

  async function start() {
    at("trouble").hidden = true;
    try {
      const reply = await fetch("data/game.json");
      if (!reply.ok) throw new Error(reply.status);
      game = await reply.json();
    } catch {
      at("trouble").hidden = false;
      return;
    }
    ids = game.pairs.map((pair) => pair.id);
    byId = Object.fromEntries(game.pairs.map((pair) => [pair.id, pair]));
    let saved = null;
    try { saved = localStorage.getItem(key); } catch { /* starts afresh */ }
    state = restore(saved, ids);
    if (state.round.length === 0 || isFinished(state)) keep(begin(state, ids, game.opening));
    show();
  }

  async function askTheCounter() {
    try {
      const reply = await fetch("api/totals");
      if (reply.ok) others = (await reply.json()) ?? {};
    } catch { /* nobody else is told of */ }
  }

  for (const [id, choice] of buttons) at(id).onclick = (event) => { if (!slipped(event)) choose(choice); };
  at("next").onclick = (event) => { if (!slipped(event)) onward(); };
  at("more").onclick = (event) => { if (!slipped(event)) another(); };
  at("again").onclick = () => (game ? show() : start());
  document.addEventListener("keydown", (event) => {
    if (event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
    const choice = { a: "A", b: "B", c: "?" }[event.key.toLowerCase()];
    const { top, bottom } = document.querySelector(".view").getBoundingClientRect();
    if (choice && game && bottom > 0 && top < innerHeight) choose(choice);
  });
  new ResizeObserver(() => {
    if (!game || at("told").hidden && at("a").disabled) return;
    drawGauge(at("gauge"), isAnswered(state) ? now() : null);
  }).observe(at("gauge"));
  start();
  askTheCounter();
}

if (typeof document !== "undefined") run();
