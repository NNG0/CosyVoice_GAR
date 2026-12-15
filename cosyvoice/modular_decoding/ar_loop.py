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
import gin.torch

# if needed
def post_process_candidates():
    """final scoring of the candidates for this model"""
    return final_out

@gin.configurable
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

            active_candidates =  Candidates(items=[
                c 
                for c in candidates.items 
                if not c.finished
                ]
            )

            finished_candidates.extend(c for c in candidates.items if c.finished) 

            if not active_candidates.items:
                candidates = Candidates(items=finished_candidates)
                break

            logits, updated_priors = self.estimation(
                    model,
                    active_candidates,
                    priors,
                    **estimation_kwargs
                    )

            print("Logits:", logits.shape)
            print("Updated priors:", len(updated_priors.items))
            updated_candidates = self.decision(
                    active_candidates, 
                    logits,
                    **decision_kwargs
                    )

            finished_candidates.extend(
                c for c in updated_candidates.items
                if c.finished
            )

            active_candidates = Candidates(
                items=[
                    c for c in updated_candidates.items
                    if not c.finished
                ]
            )

            candidates = Candidates(
                items=active_candidates.items + finished_candidates
            )

            print("Selected candidates:", len(updated_candidates.items))

            if any(condition(candidates, updated_priors) for condition in self.termination_test):
                break

            if active_candidates.items:
                yield active_candidates.items[0].tokens[-1]

            priors = self.update_prior(
                    active_candidates,
                    updated_priors,
                    **update_kwargs
                    )

            candidates = active_candidates

            print("New priors:", len(priors.items))
        print("speech_token_size:", model.speech_token_size)
        print("speech_embedding:", model.speech_embedding.weight.shape)
        print("decoder:", model.llm_decoder.weight.shape)
        print("stop_token_ids:", model.stop_token_ids)

        # Final selection/post-processing step

