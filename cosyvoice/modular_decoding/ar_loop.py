"""
Start with one model, separate the four steps for the decoding loop.
What the decoding strategy implementation can look like (how to run it and
underlying classes)
"""
from functools import partial

from cosyvoice.modular_decoding.types import Candidates, Prior
from cosyvoice.modular_decoding.estimation import Estimation
from cosyvoice.modular_decoding.termination import Termination
from cosyvoice.modular_decoding.prior import PriorUpdate
from cosyvoice.modular_decoding.decision import Decision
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
            prior: Prior,
            estimation_kwargs={},
            decision_kwargs={},
            update_kwargs={},
            termination_kwargs={},
            # decoding_hyperparam='in gin',
            ):
        # Loop until condition
        while True:
            logits, prior = self.estimation(
                    model,
                    candidates,
                    prior,
                    **estimation_kwargs
                    )
            
            candidates = self.decision(
                    candidates, 
                    logits,
                    **decision_kwargs
                    )

            if any(condition(candidates, prior) for condition in self.termination_test):
                break

            yield candidates.items[0].tokens[-1]

            prior = self.update_prior(
                    candidates,
                    prior,
                    **update_kwargs
                    )

        # Final selection/post-processing step

