"""
MedXAI GCFS (Grounded Causal Faithfulness Score)

Composite score evaluating explanation quality:
- G (Grounding Correctness): EVA-CLIP verification
- E (Explanation Robustness): Consistency across jitter transforms
- C (Causal Necessity): Impact of removing the concept
"""

import logging
from typing import Dict, List, Optional
from dataclasses import dataclass

import numpy as np

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from config import (
    TAU_E,
    TAU_C,
    VERIFY_THRESHOLD,
    JITTER_COUNT,
)
from schemas import GCFSResult
from tools.eva_clip import eva_clip_verify, verify_concept_grounding
from tools.sam_segment import sam_segment
from tools.bbox_utils import jitter_box, generate_all_jitters
from utils.tracing import get_tracer

logger = logging.getLogger(__name__)


@dataclass
class GCFSComputer:
    """
    GCFS (Grounded Causal Faithfulness Score) computer.
    
    Evaluates explanation quality through three components:
    - G: Is the concept correctly grounded in the image?
    - E: Is the grounding robust to small perturbations?
    - C: Is the concept causally necessary for the answer?
    """
    
    verify_threshold: float = VERIFY_THRESHOLD
    robustness_threshold: float = TAU_E
    necessity_threshold: float = TAU_C
    jitter_count: int = JITTER_COUNT
    
    def __post_init__(self):
        logger.info(
            f"GCFS initialized: G_thresh={self.verify_threshold}, "
            f"E_thresh={self.robustness_threshold}, C_thresh={self.necessity_threshold}"
        )
    
    def compute_G(
        self,
        image_url: str,
        mask_b64: str,
        concept: str
    ) -> float:
        """
        Compute Grounding Correctness (G).
        
        Args:
            image_url: URL to the image
            mask_b64: Base64-encoded mask
            concept: Concept name
            
        Returns:
            G score (1 if verified, 0 otherwise)
        """
        result = verify_concept_grounding(
            image_url=image_url,
            mask_b64=mask_b64,
            concept=concept,
            threshold=self.verify_threshold
        )
        
        G = result["G"]
        logger.info(f"G computation: concept='{concept}', score={result['score']:.3f}, G={G}")
        
        return G
    
    def compute_E(
        self,
        image_url: str,
        box: List[float],
        concept: str
    ) -> float:
        """
        Compute Explanation Robustness (E).
        
        Tests concept verification across multiple jittered versions
        of the bounding box.
        
        Args:
            image_url: URL to the image
            box: Original bounding box
            concept: Concept name
            
        Returns:
            E score (mean verification score across jitters)
        """
        verify_scores = []
        
        for j in range(self.jitter_count):
            try:
                # Get jittered box
                jittered = jitter_box(box, j)
                jittered_box = jittered["box"]
                
                # Segment jittered region
                seg_result = sam_segment(image_url, jittered_box)
                jittered_mask = seg_result["mask"]
                
                # Verify concept in jittered region
                result = verify_concept_grounding(
                    image_url=image_url,
                    mask_b64=jittered_mask,
                    concept=concept,
                    threshold=0.0  # Get raw score
                )
                
                verify_scores.append(result["score"])
                
            except Exception as e:
                logger.warning(f"Jitter {j} failed: {e}")
                continue
        
        if not verify_scores:
            logger.error("All jitter verifications failed!")
            return 0.0
        
        E = float(np.mean(verify_scores))
        logger.info(
            f"E computation: concept='{concept}', "
            f"mean={E:.3f}, std={np.std(verify_scores):.3f}"
        )
        
        return E
    
    def compute_C(
        self,
        P0: float,
        P_cf: float,
        P_suff: Optional[float] = None,
        epsilon: float = 1e-6
    ) -> float:
        """
        Compute Causal Relevance (C).
        
        C = max(Necessity, Sufficiency)
        - Necessity: Impact of removing concept
        - Sufficiency: Impact of keeping ONLY concept
        
        Args:
            P0: Original probability
            P_cf: Counterfactual probability (concept removed)
            P_suff: Sufficiency probability (only concept kept)
            epsilon: Small value to avoid division by zero
            
        Returns:
            C score in [0, 1]
        """
        if P0 <= 0:
            return 0.0
        
        # Necessity Score (Classic)
        C_nec = (P0 - P_cf) / (P0 + epsilon)
        C_nec = max(0.0, min(1.0, C_nec))
        
        # Sufficiency Score (New)
        C_suff = 0.0
        if P_suff is not None:
            # How much of original confidence is retained?
            C_suff = P_suff / (P0 + epsilon)
            C_suff = max(0.0, min(1.0, C_suff))
        
        # Final C is max of both (Dual-Path)
        C = max(C_nec, C_suff)
        
        logger.info(f"C computation: C_nec={C_nec:.3f}, C_suff={C_suff:.3f} -> C={C:.3f}")
        
        return C
    
    def compute(
        self,
        image_url: str,
        mask_b64: str,
        box: List[float],
        concept: str,
        P0: float,
        P_cf: float,
        skip_E: bool = False,
        **kwargs
    ) -> GCFSResult:
        """
        Compute full GCFS score.
        
        Args:
            image_url: URL to the image
            mask_b64: Base64-encoded mask
            box: Bounding box
            concept: Concept name
            P0: Original probability
            P_cf: Counterfactual probability
            skip_E: Skip robustness computation (faster)
            
        Returns:
            GCFSResult with G, E, C, and composite GCFS
        """
        tracer = get_tracer()
        
        # Compute G (grounding correctness)
        G = self.compute_G(image_url, mask_b64, concept)
        
        # Compute E (robustness) - only if G passes
        if skip_E or G == 0:
            E = 0.0 if G == 0 else 1.0
        else:
            E = self.compute_E(image_url, box, concept)
        
        # Compute C (causal relevance)
        P_suff = kwargs.get("P_suff")
        C = self.compute_C(P0, P_cf, P_suff)
        
        # Composite score
        GCFS = G * E * C
        
        result = GCFSResult(G=G, E=E, C=C, GCFS=GCFS)
        
        tracer.add("gcfs", "result", {
            "concept": concept,
            "G": G,
            "E": round(E, 4),
            "C": round(C, 4),
            "GCFS": round(GCFS, 4)
        })
        
        logger.info(
            f"GCFS complete: concept='{concept}', "
            f"G={G}, E={E:.3f}, C={C:.3f}, GCFS={GCFS:.3f}"
        )
        
        return result
    
    def passes(self, result: GCFSResult) -> bool:
        """
        Check if GCFS result passes acceptance criteria.
        
        Acceptance: G == 1 AND E >= TAU_E AND C >= TAU_C
        
        Args:
            result: GCFSResult from compute()
            
        Returns:
            True if all criteria met
        """
        return (
            result.G == 1 and
            result.E >= self.robustness_threshold and
            result.C >= self.necessity_threshold
        )
    
    def get_failure_reason(self, result: GCFSResult) -> Optional[str]:
        """
        Get the reason for GCFS failure.
        
        Args:
            result: GCFSResult from compute()
            
        Returns:
            Failure reason string or None if passed
        """
        if result.G != 1:
            return "G_fail"
        elif result.E < self.robustness_threshold:
            return "E_fail"
        elif result.C < self.necessity_threshold:
            return "C_fail"
        return None


# Convenience function
def compute_gcfs(
    G_verify_score: float,
    E_scores: List[float],
    P0: float,
    P_cf: float
) -> Dict:
    """
    Compute GCFS from pre-computed component scores.
    
    Args:
        G_verify_score: EVA-CLIP verification score
        E_scores: List of verification scores from jitter tests
        P0: Original probability
        P_cf: Counterfactual probability
        
    Returns:
        Dict with G, E, C, GCFS
    """
    # G: Binary based on threshold
    G = 1 if G_verify_score >= VERIFY_THRESHOLD else 0
    
    # E: Mean of jitter scores
    E = float(np.mean(E_scores)) if E_scores else 0.0
    
    # C: Causal necessity
    epsilon = 1e-6
    if P0 > 0:
        C = max(0.0, min(1.0, (P0 - P_cf) / (P0 + epsilon)))
    else:
        C = 0.0
    
    # Composite
    GCFS = G * E * C
    
    return {
        "G": G,
        "E": round(E, 4),
        "C": round(C, 4),
        "GCFS": round(GCFS, 4)
    }


def full_gcfs_evaluation(
    image_url: str,
    concept: Dict,
    P0: float
) -> Dict:
    """
    Run full GCFS evaluation on a concept.
    
    Args:
        image_url: URL to the image
        concept: Dict with "concept", "mask", "box", and "ecut" keys
        P0: Original probability
        
    Returns:
        Concept dict with GCFS results added
    """
    computer = GCFSComputer()
    
    # Get P_cf from ECUT results
    P_cf = concept.get("ecut", {}).get("P_cf", P0)
    
    # Get P_suff if available (from Rescue)
    P_suff = concept.get("P_suff")
    
    result = computer.compute(
        image_url=image_url,
        mask_b64=concept["mask"],
        box=concept["box"],
        concept=concept["concept"],
        P0=P0,
        P_cf=P_cf,
        P_suff=P_suff
    )
    
    concept_result = concept.copy()
    concept_result["GCFS"] = {
        "G": result.G,
        "E": result.E,
        "C": result.C,
        "GCFS": result.GCFS
    }
    concept_result["gcfs_pass"] = computer.passes(result)
    concept_result["failure_reason"] = computer.get_failure_reason(result)
    
    return concept_result

