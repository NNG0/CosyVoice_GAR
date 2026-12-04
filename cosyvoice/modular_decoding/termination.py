from cosyvoice.modular_decoding.types import Prior
from collections.abc import Callable
from cosyvoice.modular_decoding.types import Candidates

Termination = Callable[
        [Candidates, Prior],
        bool
        ]

def eos_term(candidates: Candidates, prior: Prior, stop_token_ids: list[int]) -> bool:
    """Based on the candidates and a set of conditions, decide if can be ended.
    """
    return (len(candidates.items) > 0 and candidates.items[0].tokens[-1] in stop_token_ids)

def max_len_term(candidates: Candidates, prior: Prior, max_len: int) -> bool:
    return len(candidates.items[0].tokens) >= max_len

def any_term(candidates: Candidates, prior: Prior, conditions: list[Termination]):
    return any(condition(candidates, prior) for condition in conditions)