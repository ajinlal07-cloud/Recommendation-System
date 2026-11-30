"""
Evaluation module for CAT-SAR framework.
"""

from .metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    mrr_at_k,
    coverage_diversity_index,
    contextual_adaptation_score,
    interpretability_alignment_metric,
    learning_accuracy,
    control_overhead_ratio,
)
from .evaluator import Evaluator

__all__ = [
    "Evaluator",
    "precision_at_k",
    "recall_at_k",
    "ndcg_at_k",
    "mrr_at_k",
    "coverage_diversity_index",
    "contextual_adaptation_score",
    "interpretability_alignment_metric",
    "learning_accuracy",
    "control_overhead_ratio",
]
