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