from cosyvoice.modular_decoding.types import Termination, Priors
from cosyvoice.modular_decoding.types import Candidates

def eos_term(candidates: Candidates, priors: Priors, stop_token_ids: list[int]) -> bool:
    """Based on the candidates and a set of conditions, decide if can be ended.
    """
    return all(
            candidate.tokens
            and candidate.tokens[-1] in stop_token_ids 
            for candidate in candidates.items
            )

def max_len_term(candidates: Candidates, priors: Priors, max_len: int) -> bool:
    return all(
            len(candidate.tokens) >= max_len
            for candidate in candidates.items
            )

def any_term(candidates: Candidates, priors: Priors, conditions: list[Termination]):
    return any(condition(candidates, priors) for condition in conditions)
