"""Step 12: fill in the page from the final result, as site/index.html.

    .venv/Scripts/python.exe scripts/12_build_site.py

The words are in page/index.html. Every number of the result comes from
results/final/result.json, and the game's from site/data/, which step 11 writes.
"""

import html
import importlib.util
import json
import re
import statistics
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE, TEMPLATE = ROOT / "site", ROOT / "page" / "index.html"
_SPEC = importlib.util.spec_from_file_location("chart", Path(__file__).with_name("08_chart.py"))
chart = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(chart)

LOW, HIGH = 45, 80  # pairs of 100, the ends of the chart
WEAK = 0.2  # a close-date score below this is barely better than guessing


def fill(template: str, values: dict[str, str]) -> str:
    return re.sub(r"\{\{(\w+)\}\}", lambda found: str(values[found[1]]), template)


def across(pairs: float) -> str:
    return f"{(pairs - LOW) / (HIGH - LOW):.2%}"


def axis() -> str:
    ticks = "".join(f'<text x="{across(tick)}" y="14" text-anchor="{anchor}">{words}</text>'
                    for tick, words, anchor in ((50, "50, guessing", "middle"), (60, "60", "middle"), (70, "70", "middle"),
                                                (80, "80", "end")))
    return f'Method<svg class="axis" width="100%" height="18" aria-hidden="true">{ticks}</svg>'


def method_rows(summary: dict) -> str:
    rows = []
    for method, label in chart.ROWS:
        close, every = summary["close_date"][method], summary["all_pairs"][method]
        low, middle, high = (across(chart.right_of_100(close[key])) for key in ("low", "median", "high"))
        lines = "".join(f'<line class="tick" x1="{across(tick)}" x2="{across(tick)}" y1="0" y2="22"/>'
                        for tick in (50, 60, 70, 80))
        drawn = (f'<svg width="100%" height="22" aria-hidden="true">{lines}<line class="range" x1="{low}" x2="{high}" '
                 f'y1="11" y2="11"/><circle cx="{middle}" cy="11" r="6"/></svg>')
        kind = ' class="best"' if method == "finetuned" else ""
        rows.append(f'<tr{kind}><th scope="row">{label}{drawn}</th><td>{chart.right_of_100(close["median"]):.0f}</td>'
                    f'<td>{chart.right_of_100(every["median"]):.0f}</td></tr>')
    return "\n".join(rows)


def gap_words(feet: float) -> str:
    inches = round(feet * 12)
    if inches >= 12:
        return f"{feet:.1f} feet"
    return "less than an inch" if feet * 12 < 1 else "1 inch" if inches == 1 else f"{inches} inches"


REMOVED_FOR = dict(face="a face", plate="a license plate", view="a view nobody could judge", other="another reason")


def removals(removed: dict[str, int], played: int) -> str:
    if not removed:
        return "I removed none afterward."
    reasons = ", ".join(f"{removed[key]} for {words}" for key, words in REMOVED_FOR.items() if key in removed)
    return f"I removed {sum(removed.values())} of the {played} afterward: {reasons}."


def day(text: str) -> str:
    when = date.fromisoformat(text)
    return f"{when:%B} {when.day}, {when.year}"


def figures(failures: list[dict]) -> str:
    if not failures:
        return ""
    shown = []
    for item in failures:
        place = html.escape(f"{item['river']}, {item['state']}")
        shown.append(
            f'<figure><div class="two"><img src="photos/{item["photo_a"]}" alt="Photo A, {day(item["date_a"])}" '
            f'loading="lazy" width="720" height="405"><img src="photos/{item["photo_b"]}" '
            f'alt="Photo B, {day(item["date_b"])}" loading="lazy" width="720" height="405"></div>'
            f'<figcaption><strong>{place}.</strong> The model was {item["confidence"]:.0%} sure that {item["model"]} shows '
            f'higher water. {item["higher"]} is higher, by {gap_words(item["gap_ft"])}. On this camera the model gets '
            f'{item["right_of_100"]} of 100 pairs right.</figcaption></figure>')
    return ("  <p>These are the cameras it did worst on. For each, I show the wrong answer it was most sure of.</p>\n  "
            + "\n  ".join(shown))


def build(result: dict, split: dict, game: dict, failures: list[dict]) -> str:
    if result["rehearsal"]:
        raise ValueError("this is a rehearsal, not the final test")
    summary = result["summary"]
    model = [score for score in result["scores"] if score["method"] == result["ships"]]
    checks = {}
    for score in result["shortcuts"]["scores"]:
        checks.setdefault(score["method"], {})[score["cam_id"]] = score["close_date"]
    covered = checks["painted over"]
    moved = [covered[tag["cam_id"]] for tag in result["shortcuts"]["tags"] if tag["view"] == "moved"]
    captions = statistics.median(checks["captions left in"][cam] - covered[cam] for cam in covered)
    sure = result["cannot_tell"]

    def pairs(score: float) -> str:
        return f"{chart.right_of_100(score):.0f}"

    def average(method: str) -> str:
        return pairs(statistics.mean(score["close_date"] for score in result["scores"]
                                     if score["method"] == method and score["close_date"] is not None))

    return fill(TEMPLATE.read_text(encoding="utf-8"), dict(
        cameras=len(model), basins=len({score["huc4"] for score in model}),
        photos=f"{sum(camera['photos'] for camera in result['cameras']):,}",
        train=len(split["train"]), practice=len(split["practice"]),
        model_close=pairs(summary["close_date"]["finetuned"]["median"]),
        season_close=pairs(max(summary["close_date"][name]["median"] for name in ("season", "season_near"))),
        model_average=average(result["ships"]), season_average=average("season_near"),  # as the live record counts
        axis=axis(), methods=method_rows(summary),
        weak=sum(score["close_date"] is not None and score["close_date"] < WEAK for score in model),
        moved_cameras=len(moved), moved=pairs(statistics.median(moved)),
        answered=f"{100 * sure['answered']:.0f}", answered_right=f"{100 * sure['accuracy']:.0f}",
        practice_right=f"{100 * sure['practice']['accuracy']:.0f}", captions=f"{abs(captions):.3f}",
        failures=figures(failures), kept=sum(game["steven"].values()), steven_right=game["steven"]["right"],
        steven_unsure=game["steven"]["unsure"], model_right=game["model"]["right"],
        steven_answered=game["steven"]["right"] + game["steven"]["wrong"],
        model_answered=game["model"]["right_where_i_answered"],
        played=game["played"], removed=removals(game["removed"], game["played"])))


def main() -> None:
    try:
        game, failures = (json.loads((SITE / "data" / name).read_bytes()) for name in ("game.json", "failures.json"))
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing: run scripts/11_game_data.py first.")
    result = json.loads((ROOT / "results" / "final" / "result.json").read_bytes())
    split = json.loads((ROOT / "rules" / "split.json").read_bytes())
    (SITE / "index.html").write_text(build(result, split, game, failures), encoding="utf-8", newline="\n")
    print(f"Wrote {SITE / 'index.html'}")


if __name__ == "__main__":
    main()
