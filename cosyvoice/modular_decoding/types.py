from typing import Any
from dataclasses import dataclass
import torch

@dataclass 
class Candidate:
    tokens: list[int]
    score: float = 0.0
    
@dataclass
class Candidates:
    items: list[Candidate]

@dataclass
class Prior:
    lm_input: torch.Tensor
    cache: Any = None
    embedding: Any = None

@dataclass
class Priors:
    items: list[Prior]