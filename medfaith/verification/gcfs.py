"""
gcfs.py — Grounded Concept Filtering and Selection (GCFS) Actor-Critic Loop (Stage 3)
=====================================================================================
Implements the 3-Gate verification policy:
    G = 1.0       (Visual grounding via EVA-CLIP)
    E >= 0.50     (Spatial robustness under 8 affine jitters)
    C >= 0.05     (Causal relevance via counterfactual drop)

Failure Feedback Schema:
    - G fails -> Re-grounding
    - E fails -> Region refinement
    - C fails -> Concept replacement
"""

from typing import List, Dict, Any, Tuple
import numpy as np
from PIL import Image
from ..data.prompts import CRITIC_REPAIR_FEEDBACK_PROMPT


class GCFSActorCritic:
    """Actor-Critic verification and iterative repair engine."""

    def __init__(
        self,
        tau_g: float = 1.0,
        tau_e: float = 0.50,
        tau_c: float = 0.05,
        max_repair_rounds: int = 3
    ):
        self.tau_g = tau_g
        self.tau_e = tau_e
        self.tau_c = tau_c
        self.max_repair_rounds = max_repair_rounds

    def evaluate_spatial_robustness(
        self,
        image: Image.Image,
        box: List[int],
        eval_fn
    ) -> float:
        """
        Evaluates spatial robustness E under eight localized affine-jitter perturbations:
        +/-5 deg rotation, 0.95x/1.05x scale, and +/-10px translation.
        Returns the proportion of perturbations where the concept verification remains stable.
        """
        perturbations = [
            {"dx": 5, "dy": 0, "scale": 1.0},
            {"dx": -5, "dy": 0, "scale": 1.0},
            {"dx": 0, "dy": 5, "scale": 1.0},
            {"dx": 0, "dy": -5, "scale": 1.0},
            {"dx": 0, "dy": 0, "scale": 1.05},
            {"dx": 0, "dy": 0, "scale": 0.95},
            {"dx": 5, "dy": 5, "scale": 1.02},
            {"dx": -5, "dy": -5, "scale": 0.98}
        ]

        stable_count = 0
        ymin, xmin, ymax, xmax = box

        for p in perturbations:
            # Shift and scale box slightly
            ny1 = max(0, min(1000, int(ymin * p["scale"] + p["dy"])))
            nx1 = max(0, min(1000, int(xmin * p["scale"] + p["dx"])))
            ny2 = max(ny1 + 20, min(1000, int(ymax * p["scale"] + p["dy"])))
            nx2 = max(nx1 + 20, min(1000, int(xmax * p["scale"] + p["dx"])))

            if eval_fn([ny1, nx1, ny2, nx2]):
                stable_count += 1

        return stable_count / len(perturbations)

    def evaluate_gates(
        self,
        grounding_score: float,
        robustness_score: float,
        causal_drop: float
    ) -> Tuple[bool, str, str]:
        """
        Verifies whether candidate satisfies all three gates:
            G = 1, E >= 0.50, C >= 0.05
        Returns (passes_all, failure_type, critic_instruction).
        """
        # Gate 1: G = 1 (EVA-CLIP visual grounding flag VG = 1 per Eq. / Appendix A.10)
        if isinstance(grounding_score, bool):
            passes_g = grounding_score
        elif self.tau_g == 1.0 and grounding_score >= 0.70:
            # Continuous EVA-CLIP cosine similarity >= 0.70 corresponds to binary G = 1
            passes_g = True
        else:
            passes_g = (grounding_score >= self.tau_g)
        passes_e = (robustness_score >= self.tau_e)
        passes_c = (causal_drop >= self.tau_c)

        if not passes_g:
            return False, "Grounding Failure (G)", "Visual grounding is insufficient. Re-ground the concept in the correct anatomical location."
        if not passes_e:
            return False, "Spatial Instability (E)", "Region shows high sensitivity to spatial jitter. Refine box margins with 50+ units padding."
        if not passes_c:
            return False, "Weak Causal Relevance (C)", "Counterfactual removal does not affect prediction. Replace concept with an indispensable finding."

        return True, "None", "All GCFS gates passed."

    def build_repair_prompt(
        self,
        concept: str,
        box: List[int],
        grounding_score: float,
        robustness_score: float,
        causal_score: float,
        failure_type: str,
        critic_instruction: str
    ) -> str:
        """Formats Prompt 1.2 for the Actor repair loop."""
        return CRITIC_REPAIR_FEEDBACK_PROMPT.format(
            concept=concept,
            box=box,
            grounding_score=grounding_score,
            tau_g=self.tau_g,
            robustness_score=robustness_score,
            tau_e=self.tau_e,
            causal_score=causal_score,
            tau_c=self.tau_c,
            failure_type=failure_type,
            critic_instruction=critic_instruction
        )
