from collections.abc import Callable

from torch import Any
from cosyvoice.modular_decoding.types import Candidates
from cosyvoice.modular_decoding.types import Prior

PriorUpdate = Callable[
        [Candidates, Prior],
        Prior
        ]

def update_prior_ar(candidates: Candidates, prior: Prior, model: Any) -> Prior:
    """Updates prior before continuing, in beam search just set to candidates.
    """
    top_ids = candidates.items[0].tokens[-1]

    lm_input = model.speech_embedding.weight[top_ids].reshape(1, 1, -1)
            

    updated_prior = Prior(
        lm_input=lm_input,
        cache=prior.cache,
        embedding=prior.embedding
    )
    return updated_prior
