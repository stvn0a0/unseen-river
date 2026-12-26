"""The written pass, ship and final rules of rules/RULES.md.

A gain is the median over cameras of the model's score minus another method's
score on close-date pairs, with its 95% range.
"""

from typing import NamedTuple


class Gain(NamedTuple):
    median: float
    low: float
    high: float


def _above_zero(gain: Gain) -> bool:
    return gain.low > 0


def practice_verdict(all_pairs_median: float, close_gains_over_season: list[Gain]) -> str:
    """Returns "GO", "STOP" or "ASK" (stop and decide) for the best model on practice cameras.

    close_gains_over_season holds one gain for each of the two season methods.
    """
    if len(close_gains_over_season) != 2:
        raise ValueError("need one gain over each of both season methods")
    if any(g.low <= 0 for g in close_gains_over_season):
        return "STOP"
    beats_both = all(g.median >= 0.10 and _above_zero(g) for g in close_gains_over_season)
    return "GO" if beats_both and all_pairs_median >= 0.35 else "ASK"


def ship_finetuned(close_gain_over_small: Gain) -> bool:
    """True if the fine-tuned model ships instead of the small layer."""
    return _above_zero(close_gain_over_small)


def final_verdict(all_pairs_median: float, close_gains: dict[str, Gain]) -> str:
    """Returns "STRONG", "MODEST" or "WEAK" for the final test.

    close_gains is keyed by the method beaten: season, season_near, brightness, water.
    """
    beats = {
        name: _above_zero(close_gains[name])
        for name in ("season", "season_near", "brightness", "water")
    }
    if all_pairs_median >= 0.45 and all(beats.values()):
        return "STRONG"
    return "MODEST" if beats["season"] and beats["season_near"] else "WEAK"
