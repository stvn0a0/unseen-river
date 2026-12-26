"""Draw the README's chart of the final result: docs/images/result.svg.

    .venv/Scripts/python.exe scripts/08_chart.py

It only reads results/final/result.json. A score t becomes "right of 100" as
50 + 50t, as in RESULT.md.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "final" / "result.json"
CHART = ROOT / "docs" / "images" / "result.svg"

ROWS = [  # as in RESULT.md, best first
    ("finetuned", "Trained model"),
    ("small_layer", "Small trained layer"),
    ("water", "Amount of water in the picture"),
    ("season_near", "Time of year, nearby cameras"),
    ("season", "Time of year"),
    ("brightness", "Brightness and color"),
]
SURFACE, INK, QUIET, GRID = "#191919", "#efefef", "#9c9c9c", "#383838"
BLUE = "#338ced"  # the model
WIDTH, TOP, ROW = 760, 112, 40
LEFT, RIGHT = 270, 676  # of the plot
LOW, HIGH = 45, 80  # pairs of 100


def right_of_100(score: float) -> float:
    return 50 + 50 * score


def place(pairs: float) -> float:
    return LEFT + (pairs - LOW) / (HIGH - LOW) * (RIGHT - LEFT)


def text(x: float, y: float, words: str, color: str = INK, size: int = 14, anchor: str = "start",
         weight: int = 400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{words}</text>')


def draw(result: dict) -> str:
    if result["rehearsal"]:
        raise ValueError("this is a rehearsal, not the final test")
    found = result["summary"]["close_date"]
    cameras = found["finetuned"]["cameras"]
    bottom = TOP + ROW * len(ROWS)
    height = bottom + 48
    parts = [
        text(24, 36, "Which photo shows higher water? The trained model is right most often", size=18, weight=600),
        text(24, 60, f"Pairs in the right order, out of 100, on {cameras} cameras the model never saw. "
                     "Both photos are from", QUIET),
        text(24, 78, "about the same time of year. Dot: the middle camera. Line: 95% range.", QUIET),
    ]
    for tick in (60, 70, 80):
        parts += [f'<line x1="{place(tick):.1f}" y1="{TOP}" x2="{place(tick):.1f}" y2="{bottom}" stroke="{GRID}"/>',
                  text(place(tick), bottom + 22, str(tick), QUIET, 13, "middle")]
    parts += [f'<line x1="{place(50):.1f}" y1="{TOP}" x2="{place(50):.1f}" y2="{bottom}" stroke="{QUIET}" '
              'stroke-width="1.5" stroke-dasharray="6 4"/>',
              text(place(50), bottom + 22, "50: guessing", QUIET, 13, "middle")]
    for row, (method, label) in enumerate(ROWS):
        y = TOP + ROW * (row + 0.5)
        low, middle, high = (right_of_100(found[method][key]) for key in ("low", "median", "high"))
        best = method == "finetuned"
        color, weight = (BLUE, 600) if best else (QUIET, 400)
        parts += [text(24, y + 5, label, weight=weight),
                  f'<line x1="{place(low):.1f}" y1="{y:.1f}" x2="{place(high):.1f}" y2="{y:.1f}" stroke="{color}" '
                  'stroke-width="2" stroke-linecap="round"/>',
                  f'<circle cx="{place(middle):.1f}" cy="{y:.1f}" r="6" fill="{color}" stroke="{SURFACE}" '
                  'stroke-width="2"/>',
                  text(WIDTH - 24, y + 5, f"{middle:.0f}", anchor="end", weight=weight)]
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
        'role="img" font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif">',
        "<title>Pairs of photos put in the right order, out of 100, by method</title>",
        f'<rect width="{WIDTH}" height="{height}" rx="8" fill="{SURFACE}"/>', *parts, "</svg>", ""])


def main() -> None:
    CHART.parent.mkdir(parents=True, exist_ok=True)
    CHART.write_text(draw(json.loads(RESULT.read_text(encoding="utf-8"))), encoding="utf-8", newline="\n")
    print(f"Wrote {CHART}")


if __name__ == "__main__":
    main()
