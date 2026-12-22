"""
MedXAI ECUT (Empirical Causal Utility Test)

Statistical test for verifying causal importance of concept regions.
Uses counterfactual interventions (inpainting) and Monte Carlo p-value estimation.

The frozen VLM (LLaVA-Med) is used to score counterfactual images.
"""

import logging
from typing import Dict, List, Optional
from dataclasses import dataclass

import numpy as np

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from config import K, ALPHA
from schemas import ECUTResult
# Use frozen VLM for counterfactual scoring (Qwen via DeepInfra API)
from tools.llava_med_score import llava_med_score  # Use LLaVA-Med for better VQA-RAD accuracy
from tools.inpainting import inpaint_remove
from tools.sam_segment import sam_segment
from tools.bbox_utils import random_bbox, set_rng_seed
from utils.image_utils import compute_mask_area, base64_to_mask
from utils.tracing import get_tracer

logger = logging.getLogger(__name__)


@dataclass
class ECUTComputer:
    """
    ECUT statistical test computer.
    
    Tests whether removing a concept region causes a statistically
    significant change in model predictions compared to random regions.
    """
    
    n_samples: int = K
    alpha: float = ALPHA
    
    def __post_init__(self):
        logger.info(f"ECUT initialized: K={self.n_samples}, alpha={self.alpha}")
    
    def compute(
        self,
        image_url: str,
        question: str,
        mask_b64: str,
        P0: float
    ) -> ECUTResult:
        """
        Compute ECUT for a concept region.
        
        Args:
            image_url: URL to the original image
            question: The VQA question
            mask_b64: Base64-encoded mask of concept region
            P0: Original model probability
            
        Returns:
            ECUTResult with delta, p-value, and null distribution
        """
        tracer = get_tracer()
        
        # Get mask area for size-matched random sampling
        mask = base64_to_mask(mask_b64)
        mask_area = compute_mask_area(mask)
        
        logger.info(f"Starting ECUT: mask_area={mask_area}, K={self.n_samples}")
        
        # Step 1: Compute observed effect (counterfactual with concept removed)
        cf_result = inpaint_remove(image_url, mask_b64)
        cf_image_url = cf_result["image_url"]
        
        cf_score = llava_med_score(cf_image_url, question)
        P_cf = cf_score["P"]
        
        # Observed delta
        delta = P0 - P_cf
        
        tracer.add("ecut", "delta", delta)
        tracer.add("ecut", "P_cf", P_cf)
        
        logger.info(f"ECUT observed: P0={P0:.3f}, P_cf={P_cf:.3f}, delta={delta:.3f}")
        
        # Step 2: Build null distribution with random regions
        rand_deltas = []
        
        for k in range(self.n_samples):
            try:
                # Generate random box with similar area
                rand_result = random_bbox(image_url, target_area=mask_area)
                rand_box = rand_result["box"]
                
                # Optimization: Skip SAM for random noise samples to speed up loop
                # Just use the rectangular box mask
                from utils.image_utils import box_to_mask
                rand_mask = box_to_mask(image_url, rand_box)
                
                # Inpaint random region
                rand_cf = inpaint_remove(image_url, rand_mask)
                rand_cf_url = rand_cf["image_url"]
                
                # Score counterfactual using frozen VLM
                rand_score = llava_med_score(rand_cf_url, question)
                P_rand = rand_score["P"]
                
                # Compute random delta
                delta_rand = P0 - P_rand
                rand_deltas.append(delta_rand)
                
                if (k + 1) % 10 == 0:
                    logger.info(f"ECUT progress: {k + 1}/{self.n_samples}")
                    
            except Exception as e:
                logger.warning(f"ECUT sample {k} failed: {e}")
                continue
        
        if not rand_deltas:
            logger.error("All ECUT samples failed!")
            return ECUTResult(
                delta=delta,
                p=1.0,  # Conservative: fail if no samples
                rand_deltas=[],
                P0=P0,
                P_cf=P_cf
            )
        
        # Step 3: Compute empirical p-value
        # For "no" answers, negative deltas are meaningful (removing concept increases "no" confidence)
        # Use absolute value to treat both positive and negative effects as significant
        abs_delta = abs(delta)
        abs_rand_deltas = [abs(d) for d in rand_deltas]
        
        # Two-tailed test: count how many random absolute deltas are >= observed absolute delta
        count_greater = sum(1 for d in abs_rand_deltas if d >= abs_delta)
        p_value = (1 + count_greater) / (len(abs_rand_deltas) + 1)
        
        # Log interpretation for negative deltas
        if delta < 0:
            logger.info(f"Negative delta detected (delta={delta:.3f}): removing concept increases confidence in answer")
        
        tracer.add("ecut", "p_value", p_value)
        tracer.add("ecut", "rand_deltas_summary", {
            "mean": np.mean(rand_deltas),
            "std": np.std(rand_deltas),
            "min": min(rand_deltas),
            "max": max(rand_deltas),
            "n": len(rand_deltas)
        })
        
        logger.info(
            f"ECUT complete: delta={delta:.3f}, p={p_value:.4f}, "
            f"null_mean={np.mean(rand_deltas):.3f}±{np.std(rand_deltas):.3f}"
        )
        
        return ECUTResult(
            delta=delta,
            p=p_value,
            rand_deltas=rand_deltas,
            P0=P0,
            P_cf=P_cf
        )
    
    def passes(self, result: ECUTResult) -> bool:
        """
        Check if ECUT result passes significance threshold.
        
        Args:
            result: ECUTResult from compute()
            
        Returns:
            True if p <= alpha
        """
        return result.p <= self.alpha


# Convenience function
def compute_ecut(
    image_url: str,
    question: str,
    mask_b64: str,
    P0: float,
    n_samples: int = K,
    alpha: float = ALPHA
) -> Dict:
    """
    Compute ECUT statistical test for a concept region.
    
    Args:
        image_url: URL to the original image
        question: The VQA question
        mask_b64: Base64-encoded mask of concept region
        P0: Original model probability
        n_samples: Number of random samples (K)
        alpha: Significance threshold
        
    Returns:
        Dict with delta, p, rand_deltas, P0, P_cf
    """
    computer = ECUTComputer(n_samples=n_samples, alpha=alpha)
    result = computer.compute(image_url, question, mask_b64, P0)
    
    return {
        "delta": result.delta,
        "p": result.p,
        "rand_deltas": result.rand_deltas,
        "P0": result.P0,
        "P_cf": result.P_cf
    }


def batch_ecut(
    image_url: str,
    question: str,
    concepts: List[Dict],
    P0: float,
    n_samples: int = K
) -> List[Dict]:
    """
    Run ECUT on multiple concepts.
    
    Args:
        image_url: URL to the original image
        question: The VQA question
        concepts: List of dicts with "mask" key
        P0: Original model probability
        n_samples: Number of random samples per concept
        
    Returns:
        List of concepts with ECUT results added
    """
    results = []
    
    for concept in concepts:
        logger.info(f"Running ECUT for: {concept.get('concept', 'unknown')}")
        
        ecut_result = compute_ecut(
            image_url=image_url,
            question=question,
            mask_b64=concept["mask"],
            P0=P0,
            n_samples=n_samples
        )
        
        concept_result = concept.copy()
        concept_result["ecut"] = ecut_result
        concept_result["ecut_pass"] = ecut_result["p"] <= ALPHA
        
        results.append(concept_result)
    
    return results

