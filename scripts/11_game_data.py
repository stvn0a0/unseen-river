"""Step 11: from my answers to the data and photos of the game's page.

    .venv/Scripts/python.exe scripts/11_game_data.py river-answers.json

river-answers.json comes from the page of step 10. This writes site/data/game.json
and site/photos/, for the pairs I didn't remove, and site/data/failures.json, the
model's surest wrong answers on its five worst cameras. The model's answers are
those of the final test; it isn't run again.
"""

import argparse
import json
import sys
from pathlib import Path

from unseen_river import abstain, game_data, game_pairs, store

SITE = Path(__file__).resolve().parents[1] / "site"
WORKER_PAIRS = SITE.parent / "worker" / "pairs.js"  # the pairs whose guesses are counted
FAILURES = 5  # cameras


def judge_of_the_final_model():
    """The rule for "cannot tell", as the final test used it."""
    return abstain.load_rule(json.loads((store.ROOT / "rules" / "abstain.json").read_bytes())["model"])


def scores_of(pairs: list[dict], cams: list, predictions: dict) -> dict[str, tuple[float, float]]:
    """The model's two scores for each pair, from the predictions saved in the final test."""
    by_photo = {(cam.cam_id, name): score for cam in cams
                for name, score in zip(cam.names, predictions[cam.cam_id], strict=True)}
    return {pair["pair_id"]: (by_photo[pair["cam_id"], pair["name_a"]], by_photo[pair["cam_id"], pair["name_b"]])
            for pair in pairs}


def where_it_fails(cams: list, predictions: dict, judge) -> list[dict]:
    result = json.loads((store.ROOT / "results" / "final" / "result.json").read_bytes())
    close = {score["cam_id"]: score["close_date"] for score in result["scores"] if score["method"] == result["ships"]}
    found = game_data.worst_answers([cam for cam in cams if close[cam.cam_id] is not None], predictions, close, judge,
                                    FAILURES)
    return [failure | dict(photo_a=f"fail-{place}-a.webp", photo_b=f"fail-{place}-b.webp")
            for place, failure in enumerate(found, 1)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Make the data and photos of the game's page.")
    parser.add_argument("answers", type=Path)
    given = store.read_object(parser.parse_args(argv).answers, "answers", "remove")
    game_pairs.open_final_cameras()
    pairs = json.loads((store.DATA / "game" / "pairs.json").read_bytes())
    cams, judge = store.records("final"), judge_of_the_final_model()
    predictions = store.read_object(store.ROOT / "results" / "final" / "steps" / "predictions-finetuned.json",
                                    "result")["result"]
    places = {cam.cam_id: dict(state=cam.state, lon=cam.lon) for cam in cams}
    try:
        data = game_data.build(pairs, given["answers"], given["remove"], scores_of(pairs, cams, predictions), judge, places)
    except ValueError as error:
        sys.exit(f"Nothing written: {error}")
    failures = where_it_fails(cams, predictions, judge)
    photos = SITE / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    for old in photos.glob("*.webp"):
        old.unlink()
    kept = {item["id"] for item in data["pairs"]}
    for pair in pairs:
        if pair["pair_id"] in kept:
            for side in "ab":
                for masked, kind in ((True, ""), (False, "-original")):
                    photo = store.open_photo(pair["cam_id"], pair[f"name_{side}"], masked)
                    if masked:
                        photo = game_data.covered(pair[f"name_{side}"], photo)
                    (photos / f"{pair['pair_id']}-{side}{kind}.webp").write_bytes(game_data.photo_bytes(photo))
    for failure in failures:
        for side in "ab":
            photo = store.open_photo(failure["cam_id"], failure[f"name_{side}"])
            (photos / failure[f"photo_{side}"]).write_bytes(game_data.photo_bytes(photo))
    store.write_json(SITE / "data" / "game.json", data)
    store.write_json(SITE / "data" / "failures.json", failures)
    WORKER_PAIRS.parent.mkdir(exist_ok=True)
    WORKER_PAIRS.write_text(f"export default {json.dumps([item['id'] for item in data['pairs']])};\n", encoding="utf-8",
                            newline="\n")
    you, model = data["steven"], data["model"]
    print(f"{len(kept)} pairs kept, {len(pairs) - len(kept)} removed {data['removed']}.\n"
          f"You: {you['right']} right, {you['wrong']} wrong, {you['unsure']} can't tell. "
          f"Model: {model['right']} right, {model['wrong']} wrong.")


if __name__ == "__main__":
    main()
