from cosyvoice.modular_decoding.types import Candidate
from cosyvoice.utils.common import nucleus_sampling, random_sampling
from cosyvoice.modular_decoding.types import Candidates
import torch

def ras_decision(
        active_candidates: Candidates,
        logits: torch.Tensor, 
        finished_candidates: Candidates,
        stop_token_ids,
        min_len,
        top_p=0.8, 
        top_k=25, 
        win_size=10, 
        tau_r=0.1
        ) -> Candidates:
    """Updates the candidates using the logits by applying an objective function.
    """
    candidate = active_candidates.items[0]

    if candidate.finished:
        return active_candidates

    tokens = candidate.tokens
    
    scores = logits.squeeze(0).clone()

    

    if len(tokens) < min_len:
        scores[stop_token_ids] = -float("inf")

    top_id = nucleus_sampling(
            scores,
            top_p=top_p,
            top_k=top_k
            )

    recent = tokens[-win_size:]
    # rep_num = recent.count(top_ids)
    rep_num = (torch.tensor(recent).to(scores.device) == top_id).sum().item()

    if rep_num >= win_size * tau_r:
        scores[top_id] = -float("inf")

        top_id = random_sampling(
                weighted_scores=scores,
                decoded_tokens=tokens,
                sampling=None
                )

    new_candidate = create_candidate(
            candidate=candidate,
            token_id=top_id,
            token_score=scores.softmax(dim=-1)[top_id].item(),
            parent_idx=0,
            stop_token_ids=stop_token_ids
            )

    return Candidates(items=[new_candidate])

def beam_search_decision(
    active_candidates: Candidates,
    logits: torch.Tensor,
    finished_candidates: Candidates,
    beam_size: int = 4,
    stop_token_ids: list[int] = None,
    min_len: int = 0,
    win_size: int = 10,
    tau_r: float = 0.1,
) -> Candidates:

    stop_token_ids = stop_token_ids or []
    device = logits.device

    all_candidates = []
    print("Number of candidates:", len(active_candidates.items))
    print("Logits shape:", logits.shape)
    for i, candidate in enumerate(active_candidates.items):

        tokens = candidate.tokens

        # Convert logits to log probabilities.
        scores = logits[i].log_softmax(dim=-1)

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
        stop_scores = scores[stop_token_ids]

        best_stop_score = stop_scores.max().item()
        best_stop_id = stop_token_ids[
            stop_scores.argmax().item()
        ]

        best_token_score = scores.max().item()

        stop_rank = (
            scores > best_stop_score
        ).sum().item() + 1

        print(
            f"Best speech/special token: {best_token_score:.4f}, "
            f"Best stop token: {best_stop_score:.4f}, "
            f"Best stop ID: {best_stop_id}, "
            f"Stop rank: {stop_rank}"
        )
        top_scores, top_ids = torch.topk(scores, k=k)

        for token_id, token_score in zip(top_ids.tolist(), top_scores.tolist()):

            new_candidate = create_candidate(
                candidate=candidate,
                token_id=token_id,
                token_score=token_score,
                parent_idx=i,
                stop_token_ids=stop_token_ids,
            )

            all_candidates.append(new_candidate)

    all_candidates.extend(finished_candidates.items)
    # Keep the globally best candidates.
    all_candidates.sort(
        key=lambda candidate: candidate.score,
        reverse=True,
    )
    selected = all_candidates[:beam_size]

    print("Selected beam:")
    for i, candidate in enumerate(selected):
        print(
        f"{i}: finished={candidate.finished}, "
        f"length={len(candidate.tokens)}, "
        f"score={candidate.score:.4f}, "
        f"last_tokens={candidate.tokens[-5:]}"
        )

    return Candidates(items=all_candidates[:beam_size])

def create_candidate(
        candidate: Candidate, 
        token_id: int,
        token_score: float,
        parent_idx:int,
        stop_token_ids: list[int],
        ) -> Candidate:

    finished = token_id in stop_token_ids
    return Candidate(
            tokens=(
                candidate.tokens
                if finished
                else candidate.tokens + [token_id]
                ),
            score=candidate.score + token_score,
            parent_idx=parent_idx,
            finished=finished,
            )
