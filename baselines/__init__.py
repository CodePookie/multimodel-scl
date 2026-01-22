"""Baselines for SCL comparison."""

from baselines.clip_baseline import CLIPBaseline, CLIPBaselineResult
from baselines.embedding_only import EmbeddingOnlyBaseline, EmbeddingOnlyResult

__all__ = [
    "CLIPBaseline",
    "CLIPBaselineResult",
    "EmbeddingOnlyBaseline",
    "EmbeddingOnlyResult",
]
