from torch import Any
from cosyvoice.modular_decoding.types import Candidates, Priors
from cosyvoice.modular_decoding.types import Prior
from transformers.cache_utils import DynamicCache


def update_prior_ar(candidates: Candidates, priors: Priors, model: Any) -> Priors:
    """Updates prior before continuing, in beam search just set to candidates.
    """
    new_priors = []

    for candidate in candidates.items:

        if candidate.finished:
            new_priors.append(None)
            continue

        parent_prior = priors.items[candidate.parent_idx]
        token_id = candidate.tokens[-1]

        lm_input = model.speech_embedding.weight[token_id].reshape(1, 1, -1)

        new_priors.append(
            Prior(
                lm_input=lm_input,
                cache=clone_cache(parent_prior.cache)
                )
            )

    return Priors(items=new_priors)

def clone_cache(cache):
    if cache is None:
        return None

    legacy_cache = cache.to_legacy_cache()

    cloned_legacy_cache = tuple(
        tuple(tensor.clone() for tensor in layer)
        for layer in legacy_cache
    )

    return DynamicCache.from_legacy_cache(cloned_legacy_cache)
