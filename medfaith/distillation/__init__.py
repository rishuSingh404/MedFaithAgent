"""Distillation and RL alignment modules for MedFaithAgent."""

from .student_model import StudentVLM
from .rewards import MultiObjectiveRewardEngine
from .grpo_trainer import GRPOTrainer, DrGRPOTrainer, GSPOTrainer
