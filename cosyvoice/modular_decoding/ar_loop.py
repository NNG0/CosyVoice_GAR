"""
Start with one model, separate the four steps for the decoding loop.
What the decoding strategy implementation can look like (how to run it and
underlying classes)
"""
from functools import partial

from transformers.cache_utils import DynamicCache

from cosyvoice.modular_decoding.types import Candidates, Prior, Estimation, Decision, PriorUpdate, Priors, Termination
import torch
from torch import nn

from cosyvoice.modular_decoding.utils import get_active_pairs, get_finished_pairs

# if needed
def post_process_candidates():
    """final scoring of the candidates for this model"""
    return final_out

class ClassicLoop():
    def __init__(
            self,
            estimation: Estimation,
            decision: Decision,
            update_prior: PriorUpdate,
            termination_test: Termination | list[partial[bool]],
            ):
        self.estimation = estimation
        self.decision = decision
        self.update_prior = update_prior
        self.termination_test = termination_test
        
    def decode(
            self,
            model: torch.nn.Module,
            candidates: Candidates,
            priors: Priors,
            estimation_kwargs={},
            decision_kwargs={},
            update_kwargs={},
            termination_kwargs={},
            # decoding_hyperparam='in gin',
            ):
        # Loop until condition
        finished_candidates = []

        while True:
            print(
                f"Before estimation: "
                f"{len(candidates.items)} candidates, "
                f"{len(priors.items)} priors"
            )

            active_pairs = get_active_pairs(candidates, priors)
            finished_pairs = get_finished_pairs(candidates, priors)

            if not active_pairs:
                break

            active_candidates = Candidates(items=[c for c, _ in active_pairs])
            active_priors = Priors(items=[p for _, p in active_pairs])
            finished_candidates = Candidates(items=[c for c, _ in finished_pairs])


            logits, updated_priors = self.estimation(
                    model,
                    active_candidates,
                    active_priors,
                    **estimation_kwargs
                    )

            assert len(updated_priors.items) == len(active_candidates.items)

            print("Logits:", logits.shape)
            print("Updated priors:", len(updated_priors.items))

            updated_candidates = self.decision(
                    active_candidates, 
                    logits,
                    finished_candidates,
                    **decision_kwargs
                    )

            print("Selected candidates:", len(updated_candidates.items))

            updated_priors = self.update_prior(
                    updated_candidates,
                    updated_priors,
                    **update_kwargs
                    )
            assert len(updated_candidates.items) == len(
                updated_priors.items
            )
            candidates = updated_candidates
            priors = updated_priors

            assert len(candidates.items) == len(priors.items)

            if any(
                condition(
                    candidates,
                    priors,
                    **termination_kwargs,
                )
                for condition in self.termination_test
            ):
                break

            print("New priors:", len(priors.items))
        print("speech_token_size:", model.speech_token_size)
        print("speech_embedding:", model.speech_embedding.weight.shape)
        print("decoder:", model.llm_decoder.weight.shape)
        print("stop_token_ids:", model.stop_token_ids)

        return candidates

        # Final selection/post-processing step

