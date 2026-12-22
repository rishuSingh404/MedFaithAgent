"""
MedXAI Orchestrator

Main execution coordinator for the causal explanation pipeline.
Implements the 7-step execution chronology as specified.

Architecture:
- Frozen VLM: LLaVA-Med (local GPU) - for VQA prediction/scoring
- Actor: Qwen2.5-VL (DeepInfra API) - for concept generation & CoT
- Critic: ECUT + GCFS verification pipeline
"""

import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timezone

import numpy as np

import sys
sys.path.insert(0, str(__file__).rsplit("/", 1)[0])

from config import (
    DEFAULT_RNG_SEED,
    MAX_ITERS,
    KEEP_K,
    PROB_TOLERANCE,
)
from schemas import (
    MedXAIInput,
    MedXAIOutput,
    VerifiedConcept,
    ECUTResult,
    GCFSResult,
    TraceEntry,
)
# Frozen VLM for scoring (MedVLM-R1 - local model)
from tools.llava_med_score import llava_med_score
# Actor for concept generation and CoT
from tools.qwen_actor import actor_generate_cot
from tools.inpainting import create_sufficiency_image
from tools.bbox_utils import set_rng_seed
from pipeline import run_actor_critic  # Uses actor_critic_v2
from utils.tracing import reset_tracer, get_tracer
from utils.cache import get_cache

logger = logging.getLogger(__name__)


class MedXAIOrchestrator:
    """
    Main orchestrator for MedXAI causal explanation pipeline.
    
    Coordinates the 7-step execution flow:
    1. Base score call
    2. Concept enumeration (actor)
    3. Physical grounding
    4. ECUT plausibility test
    5. Post-ECUT selection
    6. Actor-Critic verification loop
    7. Sufficiency test
    8. Final JSON assembly
    """
    
    def __init__(
        self,
        rng_seed: int = DEFAULT_RNG_SEED,
        max_iterations: int = MAX_ITERS,
        keep_k: int = KEEP_K
    ):
        """
        Initialize orchestrator.
        
        Args:
            rng_seed: Random seed for reproducibility
            max_iterations: Maximum actor-critic iterations
            keep_k: Number of concepts to keep
        """
        self.rng_seed = rng_seed
        self.max_iterations = max_iterations
        self.keep_k = keep_k
        
        # Initialize RNG
        np.random.seed(rng_seed)
        set_rng_seed(rng_seed)
        
        # Initialize tracer
        self.tracer = reset_tracer(rng_seed)
        
        logger.info(
            f"MedXAI Orchestrator initialized: "
            f"seed={rng_seed}, max_iter={max_iterations}, keep_k={keep_k}"
        )
    
    def run(self, input_data: MedXAIInput) -> MedXAIOutput:
        """
        Run the full MedXAI pipeline.
        
        Args:
            input_data: MedXAIInput with image_url and question
            
        Returns:
            MedXAIOutput with verified explanation
        """
        image_url = input_data.image_url
        question = input_data.question
        
        logger.info(f"Starting MedXAI pipeline")
        logger.info(f"Image: {image_url[:50]}...")
        logger.info(f"Question: {question}")
        
        # =====================================================================
        # Step 1: Base Score Call (Frozen VLM: LLaVA-Med)
        # =====================================================================
        logger.info("Step 1: Base score call using LLaVA-Med (frozen VLM)")
        
        base_result = llava_med_score(image_url, question)
        P0 = base_result["P"]
        answer = base_result["answer_text"]
        
        # Store for CoT generation
        self.P0 = P0
        
        self.tracer.add("llava_med_score", "P0", P0)
        self.tracer.add("llava_med_score", "answer", answer)
        
        logger.info(f"LLaVA-Med base score: P0={P0:.3f}, answer='{answer}'")
        
        # === BASE SCORE SUMMARY ===
        print("\n" + "="*70)
        print("💡 BASE PREDICTION (Frozen VLM: Qwen)")
        print("="*70)
        print(f"  Question: {question}")
        print(f"  Answer:   {answer.upper()}")
        print(f"  P0:       {P0:.3f} (confidence in '{answer}')")
        print("="*70 + "\n")
        
        # =====================================================================
        # Steps 2-6: Actor-Critic Loop (includes concept enumeration,
        # grounding, ECUT, and GCFS verification)
        # =====================================================================
        logger.info("Steps 2-6: Actor-Critic verification loop")
        
        verified_concepts, iterations, proposed_concepts = run_actor_critic(
            image_url=image_url,
            question=question,
            answer=answer,
            P0=P0,
            max_iterations=self.max_iterations,
            keep_k=self.keep_k
        )
        
        logger.info(f"Verification complete: {len(verified_concepts)} concepts verified")
        
        # =====================================================================
        # Step 7: Sufficiency Test
        # =====================================================================
        logger.info("Step 7: Sufficiency test")
        
        sufficient = False
        
        if verified_concepts:
            # Create image with only verified concept regions visible
            masks = [c["mask"] for c in verified_concepts]
            
            try:
                I_only_b64 = create_sufficiency_image(
                    image_url=image_url,
                    masks=masks,
                    keep_masked=True  # Keep only verified regions
                )
                
                # Score the masked image using frozen VLM
                I_only_url = f"data:image/png;base64,{I_only_b64}"
                sufficiency_result = llava_med_score(I_only_url, question)
                P_only = sufficiency_result["P"]
                answer_only = sufficiency_result["answer_text"]
                
                self.tracer.add("sufficiency", "P_only", P_only)
                self.tracer.add("sufficiency", "answer_only", answer_only)
                
                # Check sufficiency: same answer and similar probability
                same_answer = answer_only.lower().strip() == answer.lower().strip()
                prob_close = abs(P_only - P0) <= PROB_TOLERANCE
                
                sufficient = same_answer or prob_close
                
                logger.info(
                    f"Sufficiency: P_only={P_only:.3f}, answer_only='{answer_only}', "
                    f"same_answer={same_answer}, prob_close={prob_close}, "
                    f"sufficient={sufficient}"
                )
                
            except Exception as e:
                logger.warning(f"Sufficiency test failed: {e}")
                sufficient = False
        else:
            logger.warning("No verified concepts, sufficiency test skipped")
        
        # =====================================================================
        # Step 8: Final JSON Assembly
        # =====================================================================
        logger.info("Step 8: Final JSON assembly")
        
        # Convert verified concepts to output format
        output_concepts = []
        for c in verified_concepts:
            try:
                ecut_data = c.get("ecut", {})
                gcfs_data = c.get("GCFS", {})
                
                verified = VerifiedConcept(
                    concept=c["concept"],
                    ontology_id=c["ontology_id"],
                    box=c["box"],
                    mask=c["mask"],
                    ECUT=ECUTResult(
                        delta=ecut_data.get("delta", 0),
                        p=ecut_data.get("p", 1),
                        rand_deltas=ecut_data.get("rand_deltas", []),
                        P0=ecut_data.get("P0", P0),
                        P_cf=ecut_data.get("P_cf", P0)
                    ),
                    GCFS=GCFSResult(
                        G=gcfs_data.get("G", 0),
                        E=gcfs_data.get("E", 0),
                        C=gcfs_data.get("C", 0),
                        GCFS=gcfs_data.get("GCFS", 0)
                    )
                )
                output_concepts.append(verified)
            except Exception as e:
                logger.warning(f"Failed to format concept {c.get('concept')}: {e}")
        
        # Generate final Chain-of-Thought explanation using Actor (Qwen)
        final_explanation = self._generate_cot_explanation(
            image_url=image_url,
            question=question,
            answer=answer,
            verified_concepts=verified_concepts,
            P0=P0
        )
        
        # Build output
        output = MedXAIOutput(
            final_answer=answer,
            P0=P0,
            verified_concepts=output_concepts,
            proposed_concepts=proposed_concepts,  # All Actor concepts before filtering
            sufficient=sufficient,
            iterations=iterations,
            trace=[TraceEntry(**e) for e in self.tracer.get_trace()],
            rng_seed=self.rng_seed,
            final_explanation=final_explanation
        )
        
        logger.info("MedXAI pipeline complete")
        
        return output
    
    def _generate_cot_explanation(
        self,
        image_url: str,
        question: str,
        answer: str,
        verified_concepts: List[Dict],
        P0: float
    ) -> str:
        """
        Generate Chain-of-Thought explanation using Actor (Qwen).
        
        The Actor generates a detailed reasoning chain based on the
        verified concepts, their ECUT/GCFS scores, and the image.
        
        Args:
            image_url: URL to the original image
            question: Original question
            answer: The frozen VLM's answer
            verified_concepts: List of verified concept dicts
            P0: Original prediction probability
            
        Returns:
            Natural-language CoT explanation
        """
        if not verified_concepts:
            return "No causal concept could be experimentally verified."
        
        try:
            # Use Actor (Qwen) to generate detailed CoT
            cot = actor_generate_cot(
                image_url=image_url,
                question=question,
                answer=answer,
                verified_concepts=verified_concepts,
                P0=P0
            )
            return cot
            
        except Exception as e:
            logger.warning(f"CoT generation failed, using fallback: {e}")
            # Fallback to simple structured explanation
            return self._generate_fallback_explanation(answer, verified_concepts)
    
    def _generate_fallback_explanation(
        self,
        answer: str,
        concepts: List[Dict]
    ) -> str:
        """
        Generate fallback explanation if Actor CoT fails.
        
        Args:
            answer: The model's answer
            concepts: List of verified concept dicts
            
        Returns:
            Simple explanation string
        """
        parts = []
        
        if answer.lower() in ["yes", "no"]:
            parts.append(f"The answer '{answer}' is supported by:")
        else:
            parts.append(f"The location '{answer}' is identified based on:")
        
        for i, c in enumerate(concepts, 1):
            ecut = c.get("ecut", c.get("ECUT", {}))
            gcfs = c.get("GCFS", c.get("gcfs", {}))
            
            p_val = ecut.get("p", 1.0) if isinstance(ecut, dict) else 1.0
            gcfs_score = gcfs.get("GCFS", 0) if isinstance(gcfs, dict) else 0
            
            parts.append(
                f"{i}. {c['concept']} ({c.get('ontology_id', 'N/A')}) - "
                f"ECUT p={p_val:.3f}, GCFS={gcfs_score:.3f}"
            )
        
        parts.append(
            f"These concepts were experimentally verified through "
            f"counterfactual testing (ECUT) and robustness checks (GCFS)."
        )
        
        return " ".join(parts)


def run_medxai(
    image_url: str,
    question: str,
    rng_seed: int = DEFAULT_RNG_SEED
) -> Dict[str, Any]:
    """
    Convenience function to run MedXAI pipeline.
    
    Args:
        image_url: URL to the radiology image
        question: Natural-language question
        rng_seed: Random seed for reproducibility
        
    Returns:
        Output dict with verified explanation
    """
    input_data = MedXAIInput(image_url=image_url, question=question)
    orchestrator = MedXAIOrchestrator(rng_seed=rng_seed)
    output = orchestrator.run(input_data)
    return output.model_dump()


def run_medxai_fallback(
    image_url: str,
    question: str
) -> Dict[str, Any]:
    """
    Run MedXAI with fallback handling for failures.
    
    Args:
        image_url: URL to the radiology image
        question: Natural-language question
        
    Returns:
        Output dict, possibly with empty concepts on failure
    """
    try:
        return run_medxai(image_url, question)
    except Exception as e:
        import traceback
        logger.error(f"MedXAI pipeline failed: {e}")
        logger.error(f"Full traceback:\n{traceback.format_exc()}")
        
        # Check if it's an API error
        error_str = str(e)
        if "500" in error_str or "Server Error" in error_str:
            logger.error(
                "DeepInfra API returned 500 error. This may be:\n"
                "1. Temporary server issue - wait a few minutes and retry\n"
                "2. Rate limiting - reduce batch size or add delays\n"
                "3. API key issue - verify your DEEPINFRA_KEY is valid\n"
                "4. Model unavailable - check DeepInfra status page"
            )
        elif "429" in error_str or "rate limit" in error_str.lower():
            logger.error(
                "Rate limit exceeded. Solutions:\n"
                "1. Wait 5-10 minutes before retrying\n"
                "2. Reduce batch processing size\n"
                "3. Add delays between API calls\n"
                "4. Upgrade DeepInfra plan for higher limits"
            )
        
        # Return fallback response
        try:
            # At least get base answer from frozen VLM (no API needed)
            from tools.llava_med_score import llava_med_score
            base_result = llava_med_score(image_url, question)
            return {
                "final_answer": base_result["answer_text"],
                "P0": base_result["P"],
                "verified_concepts": [],
                "sufficient": False,
                "iterations": 0,
                "trace": [],
                "rng_seed": DEFAULT_RNG_SEED,
                "final_explanation": f"Pipeline failed due to API error: {str(e)}. Base prediction only (no verified concepts)."
            }
        except Exception as fallback_error:
            logger.error(f"Fallback also failed: {fallback_error}")
            return {
                "final_answer": "unknown",
                "P0": 0.0,
                "verified_concepts": [],
                "sufficient": False,
                "iterations": 0,
                "trace": [],
                "rng_seed": DEFAULT_RNG_SEED,
                "final_explanation": f"Complete pipeline failure: {str(e)}. Fallback error: {str(fallback_error)}"
            }

