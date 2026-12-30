"""Exercise 5: keeping score of the live record.

Read docs/lessons/05-the-live-record.md, then replace each
`raise NotImplementedError` and run
    .venv/Scripts/python -m pytest exercises/test_05.py

A day of the record is a dictionary:
    day         "2026-12-31"
    background  True for the days before the record began
    shots       {camera: {"level": feet, "score": the model's, "season": the guess's, ...}}
    missing     {camera: the reason it has no shot}
"""

from datetime import date


def compare(new: dict, earlier: list[dict]) -> dict:
    """One new shot against earlier ones of the same camera.

    Returns {"pairs": how many have another level, "model": how many of them the
    scores put in the right order, "season": the same for the guess}. Equal scores
    count 0.5.
    """
    raise NotImplementedError


def days_to_do(last: date, newest: date) -> list[date]:
    """The days after `last` up to `newest`, oldest first.

    If there are more than 7, only the newest 7. None if last isn't before newest.
    """
    raise NotImplementedError


def summary(days: list[dict]) -> dict | None:
    """The state of the record after its last day. None if all days are background.

    Returns a dictionary with
        began, day  the first and last day that isn't background
        days        how many there are
        lost        how many are missing between the last background day and the last day
                    (or between the first and the last day, if there is no background)
        cameras     how many cameras have at least one pair
        pairs       all pairs of all counted days
        model       the average over cameras of the share right, to 4 decimals
        season      the same for the guess
        today       cameras, pairs, model and season for the last day alone
        missing     {reason: how many cameras} on the last day
    model and season are None if there are no pairs.

    Each shot of a counted day is compared with the same camera's shots from 1 to 30
    days earlier, background or not. A camera's share is all its right pairs over all
    its pairs, over all days.
    """
    raise NotImplementedError
