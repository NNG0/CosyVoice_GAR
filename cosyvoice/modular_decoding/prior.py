from torch import Any
from cosyvoice.modular_decoding.types import Candidates, Priors
from cosyvoice.modular_decoding.types import Prior


def update_prior_ar(candidates: Candidates, priors: Priors, model: Any) -> Prior:
    """Updates prior before continuing, in beam search just set to candidates.
    """
    new_priors = []

    for candidate in candidates.items:

        parent_prior = priors.items[candidate.parent_idx]
        token_id = candidate.tokens[-1]

    lm_input = model.speech_embedding.weight[token_id].reshape(1, 1, -1)

    new_priors.append(
            Prior(
                lm_input=lm_input,
                cache=parent_prior.cache
                )
            )
            


    return Priors(items=new_priors)
