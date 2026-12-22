"""
grpo_trainer.py — Verification-Aligned Reinforcement Learning (Stage 5.2)
========================================================================
Implements:
  1. Standard GRPO (Shao et al., 2024)
  2. Dr.GRPO with leave-one-out variance normalization (Liu et al., 2025b)
  3. GSPO (Group Scaled Policy Optimization)

Objective (Eq. 2 in Paper):
    J_GRPO = E[ (1/G) sum_{i=1}^G min(rho_i A_i, clip(rho_i, 1-eps, 1+eps) A_i) - beta D_KL(pi_theta || pi_ref) ]
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None
from .rewards import MultiObjectiveRewardEngine


class GRPOTrainer:
    """Base Group Relative Policy Optimization trainer."""

    def __init__(
        self,
        policy_model,
        ref_model=None,
        reward_engine: Optional[MultiObjectiveRewardEngine] = None,
        group_size: int = 8,
        learning_rate: float = 1.0e-6,
        clip_epsilon: float = 0.20,
        kl_beta: float = 0.04,
        sampling_temperature: float = 0.92,
        max_completion_length: int = 512,
        gradient_accumulation_steps: int = 8,
        max_steps: int = 600,
        lr_scheduler: str = "cosine"
    ):
        self.policy = policy_model
        self.ref_model = ref_model
        self.reward_engine = reward_engine or MultiObjectiveRewardEngine()
        self.group_size = group_size
        self.learning_rate = learning_rate
        self.clip_eps = clip_epsilon
        self.kl_beta = kl_beta
        self.temperature = sampling_temperature
        self.max_completion_length = max_completion_length
        self.grad_accum = gradient_accumulation_steps
        self.max_steps = max_steps
        self.lr_scheduler = lr_scheduler

    def get_cosine_lr(self, step: int, min_lr: float = 1.0e-7) -> float:
        """Computes cosine decayed learning rate for step t out of max_steps (Appendix A.8/A.10)."""
        if self.lr_scheduler != "cosine":
            return self.learning_rate
        progress = min(1.0, max(0.0, step / max(1, self.max_steps)))
        return min_lr + 0.5 * (self.learning_rate - min_lr) * (1.0 + float(np.cos(np.pi * progress)))

    def compute_standard_advantages(self, rewards: List[float], eps: float = 1e-8) -> np.ndarray:
        """
        Standard GRPO advantage normalization across group G:
            A_i = (R_i - mean(R)) / (std(R) + eps)
        """
        r_arr = np.array(rewards, dtype=np.float32)
        mean_r = np.mean(r_arr)
        std_r = np.std(r_arr)
        return (r_arr - mean_r) / (std_r + eps)

    def compute_dr_grpo_advantages(self, rewards: List[float], eps: float = 1e-8) -> np.ndarray:
        """
        Dr.GRPO leave-one-out variance normalization (Liu et al., 2025b).
        Eliminates sample correlation and prevents gradient divergence spikes:
            sigma_{-i}^2 = 1/(G-2) sum_{j != i} (R_j - mean(R_{-i}))^2
            A_i = (R_i - mean(R_{-i})) / sqrt(sigma_{-i}^2 + eps)
        """
        G = len(rewards)
        if G <= 2:
            return self.compute_standard_advantages(rewards, eps)

        r_arr = np.array(rewards, dtype=np.float32)
        advantages = np.zeros(G, dtype=np.float32)

        for i in range(G):
            # Leave-one-out group
            mask = np.ones(G, dtype=bool)
            mask[i] = False
            r_loo = r_arr[mask]

            mean_loo = np.mean(r_loo)
            var_loo = np.var(r_loo, ddof=1) if len(r_loo) > 1 else np.var(r_loo)

            advantages[i] = (r_arr[i] - mean_loo) / np.sqrt(var_loo + eps)

        return advantages

    def compute_grpo_loss(
        self,
        logp_theta: torch.Tensor,
        logp_old: torch.Tensor,
        advantages: torch.Tensor,
        logp_ref: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Computes clipped PPO-style surrogate policy gradient loss and KL divergence:
            rho_i = exp(logp_theta - logp_old)
            loss_surr = - min(rho_i A_i, clip(rho_i, 1-eps, 1+eps) A_i)
            loss_kl = beta * (logp_theta - logp_ref)
        """
        # Importance sampling ratio
        ratio = torch.exp(logp_theta - logp_old)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages

        policy_loss = -torch.mean(torch.min(surr1, surr2))

        # KL divergence penalty
        if logp_ref is not None:
            kl_div = torch.mean(logp_theta - logp_ref)
        else:
            kl_div = torch.tensor(0.005, device=logp_theta.device)

        total_loss = policy_loss + self.kl_beta * kl_div

        metrics = {
            "policy_loss": float(policy_loss.item()),
            "kl_div": float(kl_div.item()),
            "total_loss": float(total_loss.item()),
            "adv_mean": float(torch.mean(advantages).item()),
            "adv_std": float(torch.std(advantages).item())
        }

        return total_loss, metrics


class DrGRPOTrainer(GRPOTrainer):
    """Specialized Dr.GRPO trainer enforcing leave-one-out advantage normalization."""

    def compute_advantages(self, rewards: List[float], eps: float = 1e-8) -> np.ndarray:
        return self.compute_dr_grpo_advantages(rewards, eps)


class GSPOTrainer(GRPOTrainer):
    """
    Group Scaled Policy Optimization (GSPO) Trainer (Table 7 in paper).
    Extends Dr.GRPO with intra-group reward variance dynamic scaling:
        alpha_G = 1.0 + tanh(std(R))
        A_i^{GSPO} = alpha_G * A_i^{Dr.GRPO}
    """

    def compute_gspo_advantages(self, rewards: List[float], eps: float = 1e-8) -> np.ndarray:
        dr_advs = self.compute_dr_grpo_advantages(rewards, eps)
        r_std = float(np.std(rewards))
        scale = 1.0 + float(np.tanh(r_std))
        return dr_advs * scale

    def compute_advantages(self, rewards: List[float], eps: float = 1e-8) -> np.ndarray:
        return self.compute_gspo_advantages(rewards, eps)
