from cosyvoice.modular_decoding.types import Candidate
from cosyvoice.utils.common import nucleus_sampling
from collections.abc import Callable
from cosyvoice.modular_decoding.types import Candidates
import torch

Decision = Callable[
        [Candidates, torch.Tensor, list[int], int ,float, int, int, float],
        Candidates
        ]

def ras_decision(candidates: Candidates,
                 logits: torch.Tensor, 
                 stop_token_ids,
                 min_len,
                 top_p=0.8, 
                 top_k=25, 
                 win_size=10, 
                 tau_r=0.1) -> Candidates:
    """Updates the candidates using the logits by applying an objective function.
    """
    candidate = candidates.items[0]

    tokens = candidate.tokens
    
    scores = logits.squeeze(0).clone()

    ignore_eos = len(tokens) < min_len

    if ignore_eos:
        scores[stop_token_ids] = -float("inf")

    top_ids = nucleus_sampling(
            scores,
            top_p=top_p,
            top_k=top_k
            )
    recent = tokens[-win_size:]
    # rep_num = recent.count(top_ids)
    rep_num = (torch.tensor(recent).to(scores.device) == top_ids).sum().item()

    if rep_num >= win_size * tau_r:
        scores[top_ids] = -float("inf")

        top_ids = scores.softmax(-1).multinomial(1).item()

    new_candidate = Candidate(
            tokens = tokens + [top_ids],
            score = candidate.score,
            )
    return Candidates(items=[new_candidate])