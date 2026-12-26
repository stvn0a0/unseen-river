"""What the game's page shows for each pair: the gauge's answer, the model's and mine.

The model isn't run here. Its scores are those it gave in the final test.
"""

import collections
import io
from datetime import timedelta

from PIL import Image

from unseen_river import abstain, game_pairs, sampling

CHOICES = ("A", "B", "?")
REASONS = ("face", "plate", "view", "other")
WIDTH, QUALITY = 720, 82

STATES = dict(
    AK="Alaska", AL="Alabama", AR="Arkansas", AZ="Arizona", CA="California", CO="Colorado", CT="Connecticut",
    DC="District of Columbia", DE="Delaware", FL="Florida", GA="Georgia", HI="Hawaii", IA="Iowa", ID="Idaho",
    IL="Illinois", IN="Indiana", KS="Kansas", KY="Kentucky", LA="Louisiana", MA="Massachusetts", MD="Maryland",
    ME="Maine", MI="Michigan", MN="Minnesota", MO="Missouri", MS="Mississippi", MT="Montana", NC="North Carolina",
    ND="North Dakota", NE="Nebraska", NH="New Hampshire", NJ="New Jersey", NM="New Mexico", NV="Nevada", NY="New York",
    OH="Ohio", OK="Oklahoma", OR="Oregon", PA="Pennsylvania", PR="Puerto Rico", RI="Rhode Island",
    SC="South Carolina", SD="South Dakota", TN="Tennessee", TX="Texas", UT="Utah", VA="Virginia", VT="Vermont",
    WA="Washington", WI="Wisconsin", WV="West Virginia", WY="Wyoming")
SPELLED_OUT = dict(R="River", RV="River", C="Creek", CR="Creek", CK="Creek", BK="Brook", LK="Lake", RT="Route",
                   NR="near", ABV="above", BLW="below", BL="below", A="at")
BY_HAND = {  # where the rule below reads oddly
    "WI_Spring_Harbor_Storm_Sewer_STAFF_at_Madison": "Spring Harbor storm sewer at Madison",
    "WI_Kinnickinnic_River_near_River_Falls_RIVER": "Kinnickinnic River near River Falls",
    "CO_Gunnison_River_at_Cnty_Rd_32_below_Gunnison": "Gunnison River below Gunnison",
    "NY_Genesee_River_at_Avon_Staff_Gage": "Genesee River at Avon",
    "GA_Savannah_River_at_USACE_Dock_at_Savannah": "Savannah River at Savannah",
}
SMALL = {"at", "near", "above", "below", "of", "the", "in", "on"}


def river(cam_id: str) -> str:
    """The camera's place in readable words: "WI_JUMP_RIVER_AT_SHELDON" is "Jump River at Sheldon"."""
    if cam_id in BY_HAND:
        return BY_HAND[cam_id]
    code, *words = cam_id.split("_")
    while words[-1].upper() in (code, STATES[code].upper(), "STAFF"):
        words.pop()
    named = []
    for word in words:
        word = SPELLED_OUT.get(word.upper(), word.title() if word.isupper() else word)
        named.append(word.lower() if word.lower() in SMALL else word)
    return " ".join(named)


def photo_bytes(photo: Image.Image) -> bytes:
    """A WebP of the usual width, made from the pixels alone, so nothing hidden comes along."""
    pixels = Image.frombytes("RGB", photo.size, photo.convert("RGB").tobytes())
    if pixels.width != WIDTH:
        pixels = pixels.resize((WIDTH, round(photo.height * WIDTH / photo.width)), Image.Resampling.LANCZOS)
    saved = io.BytesIO()
    pixels.save(saved, "WEBP", quality=QUALITY, method=6)
    return saved.getvalue()


def check_answers(pairs: list[dict], answers: dict, remove: dict) -> None:
    """Raise ValueError unless every pair has an answer, and nothing else has one."""
    ids = [pair["pair_id"] for pair in pairs]
    for pair_id in ids:
        if answers.get(pair_id) not in CHOICES:
            raise ValueError(f"pair {pair_id} has no answer that counts: {answers.get(pair_id)!r}")
    if unknown := (set(answers) | set(remove)) - set(ids):
        raise ValueError(f"these aren't pairs of the game: {sorted(unknown)}")
    if odd := set(remove.values()) - set(REASONS):
        raise ValueError(f"no such reason to remove a pair: {sorted(odd)}")


def build(pairs: list[dict], answers: dict, remove: dict, scores: dict, judge, places: dict) -> dict:
    """The page's data. scores has the model's two scores by pair id, judge is abstain.load_rule()'s."""
    check_answers(pairs, answers, remove)
    shown = []
    for saved in pairs:
        pair = game_pairs.Pair(**saved)
        if pair.pair_id in remove:
            continue
        times = [sampling.taken_at(name) for name in (pair.name_a, pair.name_b)]
        place = places[pair.cam_id]
        dates = [f"{time + timedelta(hours=place['lon'] / 15):%Y-%m-%d}" for time in times]
        score_a, score_b = scores[pair.pair_id]
        verdict, confidence = judge(score_a, score_b)
        shown.append(dict(
            id=pair.pair_id, river=river(pair.cam_id), state=STATES[place["state"]],
            days_apart=game_pairs.days_apart(*times)[0], date_a=dates[0], date_b=dates[1],
            higher=pair.higher, gap_ft=round(pair.gap_ft, 2), model="A" if score_a > score_b else "B",
            confidence=round(confidence, 2), sure=verdict != abstain.CANNOT_TELL, steven=answers[pair.pair_id]))
    mine = collections.Counter("unsure" if item["steven"] == "?" else
                               "right" if item["steven"] == item["higher"] else "wrong" for item in shown)
    right = sum(item["model"] == item["higher"] for item in shown)
    return dict(
        opening=max(shown, key=lambda item: item["gap_ft"])["id"], played=len(pairs),
        removed=dict(sorted(collections.Counter(remove.values()).items())),
        steven={key: mine[key] for key in ("right", "wrong", "unsure")},
        model=dict(right=right, wrong=len(shown) - right), pairs=shown)
