"""What the game's page shows for each pair: the gauge's answer, the model's and mine.

The model isn't run here. Its scores are those it gave in the final test.
"""

import collections
import io
from datetime import timedelta

import numpy as np
from PIL import Image

from unseen_river import abstain, game_pairs, sampling
from unseen_river.baselines import local_day_of_year
from unseen_river.score import close_date_mask, pairs_right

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


# Captions the cover missed, found by eye among the game's photos. They are painted
# over where the game shows the photo. What the model was scored on stays as it is.
ALSO_COVER = {
    "NY_Owasco_Inlet_below_Aurora_Street_at_Moravia_Staff___2026-07-30T16-00-12Z.jpg": (0, 0, 290, 44),
    "NY_East_Branch_Ausable_River_at_Au_Sable_Forks___2025-12-26T15-45-04Z.jpg": (0, 518, 280, 540),
    "NY_East_Branch_Ausable_River_at_Au_Sable_Forks___2025-12-10T15-00-14Z.jpg": (0, 518, 280, 540),
}


def covered(name: str, photo: Image.Image) -> Image.Image:
    """A covered photo as the game shows it."""
    if name not in ALSO_COVER:
        return photo
    shown = photo.copy()
    shown.paste((128, 128, 128), ALSO_COVER[name])
    return shown


def photo_bytes(photo: Image.Image) -> bytes:
    """A WebP of the usual width, made from the pixels alone, so nothing hidden comes along."""
    pixels = Image.frombytes("RGB", photo.size, photo.convert("RGB").tobytes())
    if pixels.width != WIDTH:
        pixels = pixels.resize((WIDTH, round(photo.height * WIDTH / photo.width)), Image.Resampling.LANCZOS)
    saved = io.BytesIO()
    pixels.save(saved, "WEBP", quality=QUALITY, method=6)
    return saved.getvalue()


def local_date(name: str, lon: float) -> str:
    """The date at the camera, by the sun, on which a photo was taken."""
    return f"{sampling.taken_at(name) + timedelta(hours=lon / 15):%Y-%m-%d}"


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
        score_a, score_b = scores[pair.pair_id]
        verdict, confidence = judge(score_a, score_b)
        shown.append(dict(
            id=pair.pair_id, river=river(pair.cam_id), state=STATES[place["state"]],
            days_apart=game_pairs.days_apart(*times)[0],
            date_a=local_date(pair.name_a, place["lon"]), date_b=local_date(pair.name_b, place["lon"]),
            higher=pair.higher, gap_ft=round(pair.gap_ft, 2), model="A" if score_a > score_b else "B",
            confidence=round(confidence, 2), sure=verdict != abstain.CANNOT_TELL, steven=answers[pair.pair_id]))
    mine = collections.Counter("unsure" if item["steven"] == "?" else
                               "right" if item["steven"] == item["higher"] else "wrong" for item in shown)
    right = sum(item["model"] == item["higher"] for item in shown)
    return dict(
        opening=max(shown, key=lambda item: item["gap_ft"])["id"], played=len(pairs),
        removed=dict(sorted(collections.Counter(remove.values()).items())),
        steven={key: mine[key] for key in ("right", "wrong", "unsure")},
        model=dict(right=right, wrong=len(shown) - right, right_where_i_answered=sum(
            item["model"] == item["higher"] for item in shown if item["steven"] != "?")), pairs=shown)


def worst_answers(cams: list, scores: dict[str, list[float]], close: dict[str, float], judge, count: int = 5) -> list[dict]:
    """The wrong answer the model was surest of, on each of the cameras it did worst on.

    close has each camera's close-date score. As in that score, a pair counts if
    its days of the year are at most 30 apart and its levels differ. Photo A is
    the earlier one.
    """
    found = []
    for cam in sorted(cams, key=lambda cam: (close[cam.cam_id], cam.cam_id))[:count]:
        given = np.asarray(scores[cam.cam_id], dtype=float)
        i, j = np.triu_indices(len(given), 1)  # photos are oldest first, so i is the earlier one
        lead = given[i] - given[j]
        wrong = (close_date_mask(local_day_of_year(cam.times, cam.lon))[i, j]
                 & (np.sign(lead) * np.sign(cam.levels[i] - cam.levels[j]) < 0))
        surest = np.flatnonzero(wrong)[np.argmax(np.abs(lead[wrong]))]
        a, b = i[surest], j[surest]
        found.append(dict(
            cam_id=cam.cam_id, name_a=cam.names[a], name_b=cam.names[b], river=river(cam.cam_id), state=STATES[cam.state],
            date_a=local_date(cam.names[a], cam.lon), date_b=local_date(cam.names[b], cam.lon),
            model="A" if given[a] > given[b] else "B", higher="A" if cam.levels[a] > cam.levels[b] else "B",
            gap_ft=round(float(abs(cam.levels[a] - cam.levels[b])), 2),
            confidence=round(judge(given[a], given[b])[1], 2), right_of_100=round(100 * pairs_right(close[cam.cam_id]))))
    return found
