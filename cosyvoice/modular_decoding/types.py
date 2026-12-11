from collections.abc import Callable
from typing import Any
from dataclasses import dataclass
import torch

@dataclass 
class Candidate:
    tokens: list[int]
    score: float = 0.0
    parent_idx: int | None = None
    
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
            [Any, Candidates, Prior],
            tuple[torch.Tensor, Prior]
            ]

Decision = Callable[
        [Candidates, torch.Tensor, list[int], int ,float, int, int, float],
        Candidates
        ]

PriorUpdate = Callable[
        [Candidates, Prior],
        Prior
        ]

Termination = Callable[
        [Candidates, Prior],
        bool
        ]

