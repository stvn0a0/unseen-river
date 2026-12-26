""""Cannot tell": from the gap between two scores to a probability, and a cutoff below it.

A pair's gap is the difference of its two photos' scores. The probability that
the higher score is the higher water is sigmoid(|gap| / scale). The model says
"cannot tell" when that is below the cutoff. scripts/06c_abstain.py fits the
scale and the cutoff once, on practice cameras, and saves them in
rules/abstain.json. The final test uses them through apply_rule(), the game through load_rule().

Equal scores (gap 0) give probability 0.5 whatever the scale, so they say nothing
about it, and count as half right. They name no photo, so they are never
answered, though they stay among all pairs when the share answered is counted.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np

from unseen_river import finetune, small_layer, store
from unseen_river.baselines import local_day_of_year
from unseen_river.score import MIN_PAIRS, close_date_mask

CANNOT_TELL = "cannot tell"
TARGET = 0.80  # share of answered pairs that should be right
FLOOR = 0.20  # share of all pairs answered at the least
# The fitted scale stays within this factor of the typical (median) gap, either
# way. At the top even a typical gap is a coin flip, for a model no better than
# guessing; at the bottom it is certain, for a model that is never wrong.
SCALE_SPAN = 1000.0
ROUNDING = 1e-9  # sums of weights this close to the target or the floor reach it


class Cutoff(NamedTuple):
    value: float  # answer a pair if its probability is at least this
    answered: float  # share of all pairs that answers, by weight
    accuracy: float  # share of the answered pairs that are right, by weight


def _sigmoid(x):
    """For x of 0 or more, where nothing can overflow."""
    return 1 / (1 + np.exp(-x))


def probability(gap, scale: float):
    """The chance that the photo with the higher score shows higher water: sigmoid(|gap| / scale).

    gap is one number or an array of them.
    """
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError(f"the scale must be a number above 0, not {scale}")
    if not np.all(np.isfinite(gap)):
        raise ValueError("a gap must be finite: is a score broken?")
    found = _sigmoid(np.abs(gap) / scale)
    return float(found) if np.ndim(found) == 0 else found


def _checked(values: np.ndarray, right: np.ndarray, weights: np.ndarray | None):
    """The three as float arrays in step, with equal weights if none are given."""
    values, right = np.asarray(values, dtype=float), np.asarray(right, dtype=float)
    weights = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=float)
    if values.ndim != 1 or right.shape != values.shape or weights.shape != values.shape:
        raise ValueError("there must be one value, one result and one weight for each pair")
    if not (np.all(np.isfinite(values)) and np.all((right >= 0) & (right <= 1))):
        raise ValueError("values must be finite, and results from 0 (wrong) to 1 (right)")
    if not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("weights must be above 0")
    return values, right, weights


def fit_scale(gaps: np.ndarray, correct: np.ndarray, weights: np.ndarray | None = None) -> float:
    """The scale that makes the pairs' results most likely under sigmoid(|gap| / scale).

    correct is 1 for a pair put in the right order, 0 for wrong and 0.5 for equal
    scores. The result is within SCALE_SPAN times the median gap: the largest
    such scale for a model no better than guessing, the smallest for one that is
    never wrong. With no gap above 0 every scale fits equally, and it is 1.
    """
    gaps, correct, weights = _checked(gaps, correct, weights)
    gaps = np.abs(gaps)
    told = gaps > 0
    gaps, correct, weights = gaps[told], correct[told], weights[told]
    if not len(gaps):
        return 1.0
    typical = float(np.median(gaps))

    def slope(rate):
        """How fast the pairs get less likely as 1/scale grows past rate. It only rises with rate."""
        return np.sum(weights * gaps * (_sigmoid(gaps * rate) - correct))

    low, high = 1 / (typical * SCALE_SPAN), SCALE_SPAN / typical
    if slope(low) >= 0:
        return typical * SCALE_SPAN
    if slope(high) <= 0:
        return typical / SCALE_SPAN
    for _ in range(100):  # halve the range by ratio until it can't be told apart
        middle = float(np.sqrt(low * high))
        low, high = (middle, high) if slope(middle) < 0 else (low, middle)
    return float(1 / np.sqrt(low * high))


def pick_cutoff(prob: np.ndarray, right: np.ndarray, target: float = TARGET, floor: float = FLOOR,
                weights: np.ndarray | None = None) -> Cutoff:
    """The lowest cutoff whose answered pairs are at least target right.

    A pair is answered if its probability is at or above the cutoff, so pairs of
    the same probability are answered together, and pairs at 0.5 (equal scores)
    never. If that cutoff would answer less than floor of all pairs, or none
    reaches target, it is instead the one that answers the smallest share of at
    least floor, and accuracy says how often that is right. Should equal scores
    leave less than floor to answer, everything else is answered.

    Raises ValueError if no pair could be answered.
    """
    prob, right, weights = _checked(prob, right, weights)
    order = np.argsort(-prob, kind="stable")
    prob, right, weights, total = prob[order], right[order], weights[order], weights.sum()
    # The last pair of each run of equal probabilities: the places a cutoff can be.
    ends = np.flatnonzero(np.r_[prob[1:] != prob[:-1], True]) if len(prob) else np.empty(0, int)
    ends = ends[prob[ends] > 0.5]
    if not len(ends):
        raise ValueError("no pair can be answered: there are none, or all have equal scores")
    answered_weight = np.cumsum(weights)[ends]
    answered = answered_weight / total
    accuracy = np.cumsum(weights * right)[ends] / answered_weight
    enough = answered >= floor - ROUNDING
    good = np.flatnonzero(enough & (accuracy >= target - ROUNDING))
    if len(good):
        chosen = good[-1]
    else:
        chosen = np.argmax(enough) if enough.any() else len(ends) - 1
    # The shares are rounded, or all of the weight could come out as 0.999999999999998.
    return Cutoff(float(prob[ends[chosen]]), round(float(answered[chosen]), 12), round(float(accuracy[chosen]), 12))


def camera_pairs(cams: list[store.CameraRecord],
                 preds: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """The pairs to fit on, as (gaps, right, weights, cameras used).

    preds holds each camera's scores, in step with its photos. A pair counts if
    its days of the year are close (score.close_date_mask) and its levels differ.
    right is 1, 0, or 0.5 for equal scores. Each camera's pairs share a weight of
    1, and a camera with fewer than score.MIN_PAIRS pairs is left out, as in the
    score.
    """
    gaps, right, weights = [], [], []
    for cam, pred in zip(cams, preds, strict=True):
        pred = np.asarray(pred, dtype=float)
        if pred.shape != cam.levels.shape or not np.all(np.isfinite(pred)):
            raise ValueError(f"camera {cam.cam_id} needs one finite score for each photo")
        i, j = np.triu_indices(len(cam.levels), 1)
        close = close_date_mask(local_day_of_year(cam.times, cam.lon))
        use = close[i, j] & (cam.levels[i] != cam.levels[j])
        i, j = i[use], j[use]
        if len(i) < MIN_PAIRS:
            continue
        lead = pred[i] - pred[j]
        gaps.append(np.abs(lead))
        right.append((1 + np.sign(lead) * np.sign(cam.levels[i] - cam.levels[j])) / 2)
        weights.append(np.full(len(i), 1 / len(i)))
    if not gaps:
        return np.empty(0), np.empty(0), np.empty(0), 0
    return np.concatenate(gaps), np.concatenate(right), np.concatenate(weights), len(gaps)


def model_id(decision: dict, settings: dict, root: Path | None = None) -> str:
    """A name for the model that ships, which changes when the model does.

    decision and settings are decision.json and simple.json's "settings". The
    fine-tuned model is known by its weights file under root. The small layer has
    none saved, so it is known by what it is fitted from.
    """
    if decision["ships"] == "finetuned":
        with open(finetune.saved_weights((root or store.ROOT) / decision["run"]), "rb") as file:
            return f"finetuned:{hashlib.file_digest(file, 'sha256').hexdigest()}"
    made_from = dict(settings=settings, train=decision["inputs"]["train"],
                     revision=small_layer.BACKBONES[settings["backbone"]][1],
                     features=small_layer.FEATURES_VERSION)
    return f"small_layer:{hashlib.sha256(json.dumps(made_from, sort_keys=True).encode()).hexdigest()}"


def saved_rule(model: str, path: Path | None = None) -> dict:
    """What scripts/06c_abstain.py saved. Raises ValueError if it was made for another model than this one."""
    path = path or store.ROOT / "rules" / "abstain.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/06c_abstain.py first")
    saved = store.read_object(path, "model", "scale", "cutoff")
    if saved["model"] != model:
        raise ValueError(f"{path} was made for another model ({saved['model']}), not {model}")
    return saved


def apply_rule(rule: dict, gaps: np.ndarray, right: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """The share of camera_pairs' pairs that a saved_rule() answers, and the share of those that are right.

    Both are by weight. The first is NaN without any pair, the second if none is answered.
    """
    if not len(gaps):
        return float("nan"), float("nan")
    prob = probability(gaps, rule["scale"])
    told = (prob > 0.5) & (prob >= rule["cutoff"])
    accuracy = np.average(right[told], weights=weights[told]) if told.any() else float("nan")
    return float(weights[told].sum() / weights.sum()), float(accuracy)


def load_rule(model: str, path: Path | None = None) -> Callable[[float, float], tuple[str, float]]:
    """The saved rule, as a function of two photos' scores from the model named by model_id().

    It returns ("first", "second" or CANNOT_TELL, the probability that the higher
    score is right). Raises ValueError if the rule was made for another model.
    """
    rule = saved_rule(model, path)
    scale, cutoff = rule["scale"], rule["cutoff"]

    def judge(score_first: float, score_second: float) -> tuple[str, float]:
        chance = probability(float(score_first) - float(score_second), scale)
        if chance <= 0.5 or chance < cutoff:
            return CANNOT_TELL, chance
        return ("first" if score_first > score_second else "second"), chance

    return judge
