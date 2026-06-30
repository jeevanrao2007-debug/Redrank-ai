from __future__ import annotations

from dataclasses import dataclass

from src.constants import DEFAULT_SCORE, TOP_K


@dataclass(frozen=True)
class RankingConfig:
    top_k: int = TOP_K
    minimum_score: float = DEFAULT_SCORE
    random_seed: int = 42
