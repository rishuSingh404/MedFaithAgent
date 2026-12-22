"""
MedXAI Qwen Critic Tool

Critic API module that:
1. Analyzes Actor's proposed concepts
2. Generates feedback on why concepts passed/failed verification
3. Produces the final Grounded CoT explanation for SFT training
"""

import os
import re
import logging
from typing import List, Dict, Optional

from config import DEEPINFRA_KEY, QWEN_MODEL
from tools.qwen_actor import QwenActor

logger = logging.getLogger(__name__)


class QwenCritic:
    """
    Critic that generates feedback and CoT based on verification results.
    
    Used during SFT dataset generation to create training targets.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize Critic (uses same Qwen model as Actor)."""
        self.api_key = api_key or DEEPINFRA_KEY
        # Reuse Actor's API infrastructure
        self._actor = QwenActor(api_key=self.api_key)
    
    def generate_feedback_and_cot(
        self,
        image_url: str,
        question: str,
        answer: str,
        P0: float,
        proposed_concepts: List[Dict],
        verified_concepts: List[Dict],
        rejected_concepts: List[Dict]
    ) -> Dict:
        """
        Generate Critic feedback and final Grounded CoT.
        
        Args:
            image_url: Path to the radiology image
            question: The VQA question
            answer: The VLM's answer
            P0: Original prediction confidence
            proposed_concepts: All concepts Actor proposed
            verified_concepts: Concepts that passed ECUT/GCFS
            rejected_concepts: Concepts that failed verification
            
        Returns:
            Dict with:
            - failure_analysis: Why rejected concepts failed
            - success_explanation: Why verified concepts succeeded
            - grounded_cot: Final explanation with inline bboxes
            - training_guidance: How Actor should improve
        """
        # Build verified concepts summary
        verified_lines = []
        for c in verified_concepts:
            ecut = c.get("ECUT", c.get("ecut", {}))
            gcfs = c.get("GCFS", c.get("gcfs", {}))
            box = c.get("box_normalized") or c.get("box", [0, 0, 0, 0])
            
            p_val = ecut.get("p", 1.0) if isinstance(ecut, dict) else 1.0
            delta = ecut.get("delta", 0) if isinstance(ecut, dict) else 0
            gcfs_score = gcfs.get("GCFS", 0) if isinstance(gcfs, dict) else 0
            
            box_str = f"[{int(box[0])}, {int(box[1])}, {int(box[2])}, {int(box[3])}]"
            verified_lines.append(
                f"- {c['concept']} {box_str}: ECUT p={p_val:.4f}, Δconf={delta:.2%}, GCFS={gcfs_score:.3f} ✓ PASSED"
            )
        
        # Build rejected concepts summary
        rejected_lines = []
        for c in rejected_concepts:
            ecut = c.get("ECUT", c.get("ecut", {}))
            gcfs = c.get("GCFS", c.get("gcfs", {}))
            box = c.get("box_normalized") or c.get("box", [0, 0, 0, 0])
            
            p_val = ecut.get("p", 1.0) if isinstance(ecut, dict) else 1.0
            delta = ecut.get("delta", 0) if isinstance(ecut, dict) else 0
            gcfs_score = gcfs.get("GCFS", 0) if isinstance(gcfs, dict) else 0
            failure_type = gcfs.get("failure_type", c.get("failure_type", "UNKNOWN"))
            
            box_str = f"[{int(box[0])}, {int(box[1])}, {int(box[2])}, {int(box[3])}]"
            rejected_lines.append(
                f"- {c['concept']} {box_str}: ECUT p={p_val:.4f}, Δconf={delta:.2%}, GCFS={gcfs_score:.3f} ✗ FAILED ({failure_type})"
            )
        
        verified_str = "\n".join(verified_lines) if verified_lines else "None passed verification."
        rejected_str = "\n".join(rejected_lines) if rejected_lines else "None rejected."
        
        prompt = f"""You are a radiology XAI Critic evaluating an Actor's concept proposals.

TASK: Analyze the verification results and generate:
1. Failure analysis for rejected concepts
2. Success explanation for verified concepts  
3. A final Grounded Chain-of-Thought explanation
4. Training guidance for the Actor

---
CONTEXT:
Question: "{question}"
VLM Answer: "{answer}"
VLM Confidence (P0): {P0:.3f}

---
VERIFIED CONCEPTS (passed statistical causal testing):
{verified_str}

REJECTED CONCEPTS (failed verification):
{rejected_str}

---
OUTPUT FORMAT (use these exact section headers):

## FAILURE ANALYSIS
[For each rejected concept, explain WHY it failed. Reference the p-values and GCFS scores.
E.g., "Clavicles failed ECUT (p=0.45) because removing this region did not significantly reduce model confidence, indicating it is not causally necessary."]

## SUCCESS EXPLANATION  
[For each verified concept, explain WHY it passed and what visual features make it causally necessary.]

## GROUNDED COT
[Generate a natural language explanation using ONLY the verified concepts.
CRITICAL: Every concept mention MUST include its bbox: **Concept Name `[ymin, xmin, ymax, xmax]`**
Example: "I observe the **Aortic Arch `[180, 380, 280, 520]`** shows widening..."]

## TRAINING GUIDANCE
[Brief advice for the Actor on how to choose better concepts next time.
E.g., "The Actor should prioritize concepts in the region most relevant to the question (aortic structures for aneurysm questions) and avoid peripheral anatomy like clavicles."]
"""

        response = self._actor._make_request(image_url, prompt, temperature=0.0, max_tokens=800)
        text = response["choices"][0]["message"]["content"]
        
        # Parse sections from response
        result = self._parse_critic_response(text)
        
        logger.info(f"Critic generated feedback ({len(text)} chars)")
        
        return result
    
    def _parse_critic_response(self, text: str) -> Dict:
        """Parse the structured Critic response into sections."""
        result = {
            "failure_analysis": "",
            "success_explanation": "",
            "grounded_cot": "",
            "training_guidance": "",
            "raw_response": text
        }
        
        # Extract sections using headers
        sections = {
            "FAILURE ANALYSIS": "failure_analysis",
            "SUCCESS EXPLANATION": "success_explanation", 
            "GROUNDED COT": "grounded_cot",
            "TRAINING GUIDANCE": "training_guidance"
        }
        
        current_section = None
        current_content = []
        
        for line in text.split("\n"):
            # Check if this line is a section header
            header_found = False
            for header, key in sections.items():
                if header in line.upper():
                    # Save previous section
                    if current_section:
                        result[current_section] = "\n".join(current_content).strip()
                    current_section = key
                    current_content = []
                    header_found = True
                    break
            
            if not header_found and current_section:
                current_content.append(line)
        
        # Save last section
        if current_section:
            result[current_section] = "\n".join(current_content).strip()
        
        return result


# Global instance
_critic: Optional[QwenCritic] = None


def get_critic() -> QwenCritic:
    """Get or create global Critic instance."""
    global _critic
    if _critic is None:
        _critic = QwenCritic()
    return _critic


def critic_generate_feedback(
    image_url: str,
    question: str,
    answer: str,
    P0: float,
    proposed_concepts: List[Dict],
    verified_concepts: List[Dict],
    rejected_concepts: List[Dict]
) -> Dict:
    """
    Wrapper function for Critic feedback generation.
    
    Returns dict with failure_analysis, success_explanation, grounded_cot, training_guidance.
    """
    critic = get_critic()
    return critic.generate_feedback_and_cot(
        image_url=image_url,
        question=question,
        answer=answer,
        P0=P0,
        proposed_concepts=proposed_concepts,
        verified_concepts=verified_concepts,
        rejected_concepts=rejected_concepts
    )
