"""Comprehensive Benchmark Evaluation Suite and Baseline Implementations."""

from .judge import MultimodalJudgeClient
from .metrics import compute_accuracy, evaluate_semantic_matching, evaluate_sufficiency, evaluate_necessity, evaluate_faithfulness
from .evaluator import BenchmarkEvaluator
from .baselines import BaselineRunner
