"""Exercise 2: the loss for a batch of pairs.

Read docs/lessons/02-pairwise-loss.md, then replace `raise NotImplementedError`
and run
    .venv/Scripts/python -m pytest exercises/test_02.py
"""

import torch


def pair_loss(score_a: torch.Tensor, score_b: torch.Tensor, a_higher: torch.Tensor) -> torch.Tensor:
    """The average over the pairs of ln(1 + e^(-lead)).

    score_a[k] and score_b[k] are the scores of pair k's two photos, and
    a_higher[k] is True if photo A really shows higher water. The lead is the
    higher photo's score minus the other's.

    Return a tensor holding one number. It has to stay finite for a lead of
    -1000, where e^1000 is too big for a computer.

    Hints: torch.where picks between two tensors, one place at a time;
    torch.nn.functional.softplus(x) is ln(1 + e^x) and copes with a large x.
    """
    raise NotImplementedError
