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

def beam_search_decision(
    candidates: Candidates,
    logits: torch.Tensor,
    beam_size: int = 4,
    stop_token_ids: list[int] = None,
    min_len: int = 0,
    win_size: int = 10,
    tau_r: float = 0.1,
) -> Candidates:

    stop_token_ids = stop_token_ids or []
    device = logits.device

    all_candidates = []
    print("Number of candidates:", len(candidates.items))
    print("Logits shape:", logits.shape)
    for i, candidate in enumerate(candidates.items):

        tokens = candidate.tokens

        # Convert logits to log probabilities.
        scores = logits[i].log_softmax(dim=-1).clone()

        # Suppress EOS before minimum length.
        if len(tokens) < min_len:
            scores[stop_token_ids] = -float("inf")

        # RAS repetition filtering.
        recent = tokens[-win_size:]

        if recent:
            recent_tensor = torch.tensor(
                recent,
                dtype=torch.long,
                device=device,
            )

            token_counts = torch.bincount(
                recent_tensor,
                minlength=scores.numel(),
            )

            repetition_threshold = win_size * tau_r

            repeated_tokens = token_counts >= repetition_threshold
            scores[repeated_tokens] = -float("inf")

        # Select the best continuations for this candidate.
        k = min(beam_size, (torch.isfinite(scores)).sum().item())

        if k == 0:
            continue

        top_scores, top_ids = torch.topk(scores, k=k)

        for token_id, token_score in zip(top_ids.tolist(), top_scores.tolist()):

            new_candidate = Candidate(
                tokens=tokens + [token_id],
                score=candidate.score + token_score,
            )

            all_candidates.append(new_candidate)

    # Keep the globally best candidates.
    all_candidates.sort(
        key=lambda candidate: candidate.score,
        reverse=True,
    )

    return Candidates(items=all_candidates[:beam_size])