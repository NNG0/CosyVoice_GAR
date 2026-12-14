from collections.abc import Callable
from typing import Any
from dataclasses import dataclass
import torch

@dataclass 
class Candidate:
    tokens: list[int]
    score: float = 0.0
    parent_idx: int | None = None,
    finished: bool = False
    
@dataclass
class Candidates:
    items: list[Candidate]

@dataclass
class Prior:
    lm_input: torch.Tensor
    cache: Any = None

@dataclass
class Priors:
    items: list[Prior]


Estimation = Callable[
            [Any, Candidates, Priors],
            tuple[torch.Tensor, Priors]
            ]

Decision = Callable[
        [Candidates, torch.Tensor, list[int], int ,float, int, int, float],
        Candidates
        ]

PriorUpdate = Callable[
        [Candidates, Priors],
        Priors
        ]

Termination = Callable[
        [Candidates, Priors],
        bool
        ]
