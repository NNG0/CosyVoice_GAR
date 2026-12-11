from typing import Any
from collections.abc import Callable
from cosyvoice.modular_decoding.types import Prior
from cosyvoice.modular_decoding.types import Candidates
import torch
from torch import nn

Estimation = Callable[
            [Any, Candidates, Prior],
            tuple[torch.Tensor, Prior]
            ]

def estimation(model: torch.nn.Module, candidates: Candidates, prior: Prior):
    """Passes the prior and representation to the model to get most likely
    continuation tokens.
    """
    y_pred, cache = model.llm.forward_one_step(
            prior.lm_input,
            masks=torch.tril(torch.ones((1, prior.lm_input.shape[1], prior.lm_input.shape[1]), device=prior.lm_input.device)).to(torch.bool),
            cache=prior.cache
            )
    logits = model.llm_decoder(y_pred[:, -1])
    updated_prior = Prior(
        lm_input=prior.lm_input,
        cache=cache,
        embedding=prior.embedding,
    )

    return logits, updated_prior 

def estimation_beam(
    model: torch.nn.Module,
    candidates: Candidates,
    priors: Priors,
) -> tuple[torch.Tensor, Priors]:
    """Estimate next-token logits for every active beam."""

    if len(candidates.items) != len(priors.items):
        raise ValueError(
            "Each candidate must have exactly one corresponding prior."
        )

    all_logits = []
    updated_priors = []

    for prior in priors.items:
        lm_input = prior.lm_input

        mask = torch.tril(
            torch.ones(
                (1, lm_input.shape[1], lm_input.shape[1]),
                device=lm_input.device,
                dtype=torch.bool,
            )
        )

        y_pred, cache = model.llm.forward_one_step(
            lm_input,
            masks=mask,
            cache=prior.cache,
        )

        logits = model.llm_decoder(y_pred[:, -1])

        all_logits.append(logits.squeeze(0))

        updated_priors.append(
            Prior(
                lm_input=lm_input,
                cache=cache,
            )
        )

    logits = torch.stack(all_logits, dim=0)

    return logits, Priors(items=updated_priors)