"""RESULT.md: the final test's result in words and tables, from result.json's content."""

from unseen_river import report, shortcuts
from unseen_river.score import pairs_right

# What the page leads with, word for word from rules/RULES.md.
ENDINGS = {
    "STRONG": "It can, more often than not",
    "MODEST": "A little, and here's where",
    "WEAK": "Not yet, and here's what fooled it",
}
RULES = {
    "STRONG": "All-pairs median at least 0.45, and on close-date pairs the model beats simple methods 1 to 4, "
              "each with the whole range above 0",
    "MODEST": "It beats the time-of-year guess on close-date pairs with the whole range above 0, but misses Strong",
    "WEAK": "Anything else",
}
NAMES = {
    "season": "1. Time of year only",
    "season_near": "2. Time of year, nearby cameras weighing more",
    "brightness": "3. Brightness and color",
    "water": "4. Amount of water in the picture",
    "small_layer": "5. Small trained layer",
    "finetuned": "Fine-tuned model",
}
MODELS = {"small_layer": "small trained layer", "finetuned": "fine-tuned model"}
REHEARSAL = "REHEARSAL on practice cameras. This is not the final test, and none of it is a result."


def _first_line(details: dict) -> str:
    """The line rules/RULES.md asks for if brightness or water amount does as well as the model, or nothing."""
    names = {"brightness": "Brightness and color", "water": "The amount of water in the picture"}
    found = details["as_good_as_the_model"]
    if not found:
        return ""
    gains = details["gains"]["close_date"]
    shown = " and ".join(report.with_range(gains[name]) for name in found)
    if len(found) == 2:
        return (f"Brightness and color, and the amount of water in the picture, do as well as the model: on close-date "
                f"pairs its gains over them, {shown}, do not have their whole range above 0.\n\n")
    return (f"{names[found[0]]} does as well as the model: on close-date pairs its gain over it, {shown}, "
            "does not have its whole range above 0.\n\n")


def _cells(entry: dict) -> str:
    if not entry["cameras"]:
        return "no score | | 0"
    low, middle, high = (100 * pairs_right(entry[key]) for key in ("low", "median", "high"))
    return f"{report.with_range(entry)} | {middle:.0f} [{low:.0f}, {high:.0f}] | {entry['cameras']}"


def _methods_table(rows: dict[str, dict[str, dict]]) -> str:
    """rows maps a name to its summary for each kind of pairs."""
    lines = ["| Method | All pairs | Right of 100 | Cameras | Close-date pairs | Right of 100 | Cameras |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {name} | {_cells(found['all_pairs'])} | {_cells(found['close_date'])} |"
              for name, found in rows.items()]
    return "\n".join(lines)


def _gains_table(rows: dict[str, dict[str, dict]]) -> str:
    lines = ["| Gain | All pairs | Close-date pairs |", "|---|---|---|"]
    lines += [f"| {name} | {report.with_range(found['all_pairs'])} | {report.with_range(found['close_date'])} |"
              for name, found in rows.items()]
    return "\n".join(lines)


def _by_method(by_column: dict[str, dict[str, dict]]) -> dict[str, dict[str, dict]]:
    """{column: {method: x}} turned round, with the methods' names."""
    return {name: {column: found[method] for column, found in by_column.items()}
            for method, name in NAMES.items() if method in by_column["close_date"]}


def _cameras(details: dict) -> str:
    cameras, scores = details["cameras"], details["scores"]
    scored = {column: {row["cam_id"] for row in scores
                       if row["method"] == details["ships"] and row[column] is not None}
              for column in ("close_date", "all_pairs")}
    basins = {cam["huc4"] for cam in cameras}
    scored_basins = {cam["huc4"] for cam in cameras if cam["cam_id"] in scored["close_date"]}
    left_out = "" if all(len(found) == len(cameras) for found in scored.values()) else (
        " The others have fewer than 10 pairs with different water levels and are left out, as the rules say.")
    empty = sum(not cam["photos"] for cam in cameras)
    before, during = (sum(map(len, details["bad_photos"][when].values())) for when in ("before", "during"))
    return (f"{len(cameras)} cameras in {len(basins)} river basins were tested, with "
            f"{sum(cam['photos'] for cam in cameras)} photos. {len(scored['close_date'])} of them have a close-date "
            f"score, in {len(scored_basins)} basins, and {len(scored['all_pairs'])} an all-pairs score."
            f"{left_out} {empty} {'has' if empty == 1 else 'have'} no usable photo.\n\n"
            f"{before} photo{' was' if before == 1 else 's were'} left out as bad before the run, and {during} became "
            "unreadable during it. `result.json` lists them.")


def _fixes(details: dict) -> str:
    """The section on code that was fixed while the run was stopped, or nothing."""
    fixes = details.get("fixes", [])
    if not fixes:
        return ""
    lines = []
    for fix in fixes:
        lines += [f"- Commit {fix['stopped']} stopped, and commit {fix['fixed']} went on.",
                  f"  - Reason for the fix: {fix['reason']}",
                  f"  - Code files changed: {', '.join(fix['files']) or 'none that the test uses'}",
                  f"  - Finished before the fix, and kept: {', '.join(fix['finished']) or 'no step'}",
                  f"  - To see the change: `git diff {fix['stopped']} {fix['fixed']}`"]
    return "\n".join([
        "## The code was fixed during the run", "",
        "A bug in the code stopped the run before there was a result. The smallest fix was made, the rehearsal and the "
        "freeze were repeated, and the run went on from its finished steps.", "", *lines, "",
        "The checksums show that the fitted models, the photos and the rules stayed the same. The rules allow no change "
        "of a setting either. The program can't check that for a setting inside a code file, but you can: compare the "
        "two versions with the command above.", "", ""])


def _headline(details: dict) -> str:
    def right(method: str, column: str) -> str:
        return f"{100 * pairs_right(details['summary'][column][method]['median']):.0f}"

    ships = details["ships"]
    return (f"The model puts {right(ships, 'close_date')} of 100 close-date pairs in the right order. The two "
            f"time-of-year methods get {right('season', 'close_date')} and {right('season_near', 'close_date')}. "
            f"On all pairs it is {right(ships, 'all_pairs')}, against {right('season', 'all_pairs')} and "
            f"{right('season_near', 'all_pairs')}.")


def _verdict(details: dict) -> str:
    median = details["summary"]["all_pairs"][details["ships"]]["median"]
    close = details["gains"]["close_date"]
    checks = [f"| All-pairs median at least 0.45 | {report.beside(median, 0.45)} | {'yes' if median >= 0.45 else 'no'} |"]
    checks += [f"| Close-date gain over {NAMES[name][3:].lower()}: whole range above 0 | "
               f"{report.with_range(close[name])} | {'yes' if close[name]['low'] > 0 else 'no'} |"
               for name in ("season", "season_near", "brightness", "water")]
    endings = [f"| {name.capitalize()} | {rule} | \"{ENDINGS[name]}\" | "
               f"{'**this one**' if name == details['verdict'] else 'no'} |" for name, rule in RULES.items()]
    return "\n".join(["| Check | Found | Met |", "|---|---|---|", *checks, "",
                      "| Ending | Rule | What it leads with | Reached |", "|---|---|---|---|", *endings, "",
                      "All three endings would have been published."])


def _why_it_shipped(details: dict) -> str:
    gain = report.with_range(details["practice_gain_over_small"])
    if details["ships"] == "finetuned":
        why = (f"The fine-tuned model shipped, because on close-date pairs from the practice cameras it beat the small "
               f"trained layer by {gain}, with the whole range above 0.")
    else:
        why = (f"The small trained layer shipped, because on close-date pairs from the practice cameras the fine-tuned "
               f"model's gain over it was {gain}, without its whole range above 0. The extra training didn't help.")
    # True whichever ships: scripts/06_tune.py decides on the average of the three runs, and seed 1 is in rules/RULES.md.
    runs = (" That gain averages the fine-tuned model's score on each camera over three training runs. The fine-tuned "
            "model tested here is the one with random seed 1, named in advance and not picked as the best of the three.")
    return why + runs + " This was decided before the final test. Both went through it, and both results are here."


def _cannot_tell(details: dict) -> str:
    found = details["cannot_tell"]

    def cells(entry: dict) -> str:
        shares = [f"{100 * entry[key]:.0f} of 100" if entry[key] is not None else "no pair"
                  for key in ("answered", "accuracy")]
        return " | ".join([*shares, str(entry["cameras"])])

    return f"""The model answers a pair only if it is sure enough. How sure was settled on the practice cameras
(`rules/abstain.json`) and used here unchanged. These are pairs close in date with different water levels, and
each camera counts the same.

| Cameras | Pairs answered | Right among those answered | Cameras counted |
|---|---|---|---|
| These | {cells(found)} |
| Practice, where it was settled | {cells(found["practice"])} |"""


def page(details: dict, shortcut_sections: str) -> str:
    """RESULT.md. shortcut_sections is shortcuts.check_sections' text."""
    ships = details["ships"]
    own = details["own_camera"]
    return f"""{REHEARSAL + chr(10) * 2 if details["rehearsal"] else ""}{_first_line(details)}# {ENDINGS[details["verdict"]]}

{_headline(details)}

{_cameras(details)}

The model is the {MODELS[ships]}. A score is the rank agreement with the gauge (0 is guessing, 1 is
perfect), as the median over cameras, with its 95% range from resampling whole river basins. "Right of 100" is
how many of 100 pairs of photos that stands for. Close-date pairs are at most 30 days of the year apart, where the
calendar barely helps.

{_fixes(details)}## The rules and the ending

{_verdict(details)}

## All methods

{_methods_table(_by_method(details["summary"]))}

For reference, not a rival: the small layer trained on {own["labeled_photos"]} labeled photos of the same camera. It is
scored on fewer photos, the ones it was not trained on, so its line can't be compared exactly with those above.

{_methods_table({"Trained on the camera itself": own["summary"]})}

## The model's gain over each method

A gain is the median over cameras of the model's score minus the other method's.

{_gains_table(_by_method(details["gains"]))}

## Fine-tuned model against small trained layer

{_gains_table({"Fine-tuned minus small layer": details["finetuned_over_small"]})}

{_why_it_shipped(details)}

## "Cannot tell"

{_cannot_tell(details)}

## Shortcut checks

These look for signs that the model reads something other than the water. They can't change the ending. A group of
fewer than {shortcuts.FEW_CAMERAS} cameras is marked: its number means little, and so does its range.

{shortcut_sections}

## Failure photos

None here yet: failure photos come later, after the game pairs are played. Each camera's scores are in `result.json`.
"""
