"""Step 11: from my answers to the data and photos of the game's page.

    .venv/Scripts/python.exe scripts/11_game_data.py river-answers.json

river-answers.json comes from the page of step 10. This writes site/data/game.json
and site/photos/, for the pairs I didn't remove. The model's answers are those of
the final test; it isn't run again.
"""

import argparse
import json
import sys
from pathlib import Path

from unseen_river import abstain, game_data, store

SITE = Path(__file__).resolve().parents[1] / "site"


def judge_of_the_final_model():
    """The rule for "cannot tell", as the final test used it."""
    return abstain.load_rule(json.loads((store.ROOT / "rules" / "abstain.json").read_bytes())["model"])


def scores_of(pairs: list[dict]) -> dict[str, tuple[float, float]]:
    """The model's two scores for each pair, from the predictions saved in the final test."""
    saved = store.read_object(store.ROOT / "results" / "final" / "steps" / "predictions-finetuned.json", "result")
    bad, found = store.bad_photos(), {}
    for pair in pairs:
        cam_id = pair["cam_id"]
        samples = store.read_object(store.DATA / "samples" / f"{cam_id}.json", "samples")["samples"]
        names = [sample["name"] for sample in samples if sample["name"] not in bad.get(cam_id, {})]
        by_name = dict(zip(names, saved["result"][cam_id], strict=True))
        found[pair["pair_id"]] = by_name[pair["name_a"]], by_name[pair["name_b"]]
    return found


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Make the data and photos of the game's page.")
    parser.add_argument("answers", type=Path)
    given = store.read_object(parser.parse_args(argv).answers, "answers", "remove")
    store.unlock_final()
    pairs = json.loads((store.DATA / "game" / "pairs.json").read_bytes())
    places = {site["cam_id"]: site for site in json.loads((store.DATA / "sites.json").read_bytes())}
    try:
        data = game_data.build(pairs, given["answers"], given["remove"], scores_of(pairs), judge_of_the_final_model(),
                               places)
    except ValueError as error:
        sys.exit(f"Nothing written: {error}")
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
                    (photos / f"{pair['pair_id']}-{side}{kind}.webp").write_bytes(game_data.photo_bytes(photo))
    store.write_json(SITE / "data" / "game.json", data)
    you, model = data["steven"], data["model"]
    print(f"{len(kept)} pairs kept, {len(pairs) - len(kept)} removed {data['removed']}.\n"
          f"You: {you['right']} right, {you['wrong']} wrong, {you['unsure']} can't tell. "
          f"Model: {model['right']} right, {model['wrong']} wrong.")


if __name__ == "__main__":
    main()
