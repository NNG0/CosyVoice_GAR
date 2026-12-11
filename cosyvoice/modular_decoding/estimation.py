from cosyvoice.modular_decoding.types import Prior, Priors
from cosyvoice.modular_decoding.types import Candidates
import torch
from torch import nn

def estimation(model: torch.nn.Module, candidates: Candidates, priors: Priors):
    """Passes the prior and representation to the model to get most likely
    continuation tokens.
    """
    all_logits = []
    updated_priors: list[Prior] = []

    for prior in priors.items:
        y_pred, cache = model.llm.forward_one_step(
                prior.lm_input,
                masks=torch.tril(torch.ones((1, prior.lm_input.shape[1], prior.lm_input.shape[1]), device=prior.lm_input.device)).to(torch.bool),
                cache=prior.cache
                )

        logits = model.llm_decoder(y_pred[:, -1])
        all_logits.append(logits.squeeze(0))

        updated_priors.append(
                Prior(
                    lm_input=prior.lm_input,
                    cache=cache,
                    )
                )

    return torch.stack(all_logits), Priors(items=updated_priors) 
