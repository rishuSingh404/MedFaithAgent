"""
MedXAI Qwen Actor Tool

Qwen2.5-VL-32B-Instruct via DeepInfra API for Actor role in actor-critic loop.
This is the reasoning model that:
1. Generates candidate clinical concepts
2. Proposes replacement concepts when verification fails
3. Generates Chain-of-Thought (CoT) explanations

Note: This is NOT the frozen VLM for scoring - that's LLaVA-Med.
"""

import re
import logging
import time
import os
from typing import Dict, Optional, List
from dataclasses import dataclass
from pathlib import Path

import requests
from PIL import Image

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from config import (
    DEEPINFRA_KEY,
    DEEPINFRA_API_URL,
    QWEN_MODEL,
    QWEN_MAX_TOKENS,
    QWEN_TEMPERATURE,
    API_REQUEST_DELAY,
)
from utils.tracing import trace_call, mask_api_key, get_tracer
from utils.cache import cached_call
from utils.image_utils import image_to_base64

logger = logging.getLogger(__name__)


class QwenActor:
    """
    Qwen2.5-VL-32B Actor for concept generation and reasoning.
    
    This is the Actor in the actor-critic loop that:
    - Proposes candidate concepts based on image and question
    - Generates replacement concepts when critic rejects
    - Creates Chain-of-Thought explanations from verified concepts
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Qwen Actor.
        
        Args:
            api_key: DeepInfra API key (uses env var if not provided)
        """
        self.api_key = api_key or DEEPINFRA_KEY
        if not self.api_key:
            raise ValueError("DEEPINFRA_KEY not set. Please provide API key.")
        
        self.api_url = DEEPINFRA_API_URL
        self.model = QWEN_MODEL
        self.max_tokens = QWEN_MAX_TOKENS
        
        logger.info(f"Initialized QwenActor with key: {mask_api_key(self.api_key)}")
    
    def _normalize_image_url(self, image_url: str) -> str:
        """
        Convert file path to data URL if needed.
        
        Args:
            image_url: File path, HTTP URL, or data URL
            
        Returns:
            Data URL or HTTP URL (API-compatible)
        """
        # Already a data URL
        if image_url.startswith("data:image"):
            return image_url
        
        # HTTP URL - keep as is
        if image_url.startswith("http://") or image_url.startswith("https://"):
            return image_url
        
        # File path - convert to data URL
        if os.path.exists(image_url) or Path(image_url).exists():
            try:
                image = Image.open(image_url).convert("RGB")
                b64 = image_to_base64(image, format="PNG")
                data_url = f"data:image/png;base64,{b64}"
                logger.debug(f"Converted file path to data URL ({len(b64)} chars)")
                return data_url
            except Exception as e:
                logger.warning(f"Failed to convert file to data URL: {e}, using as-is")
                return image_url
        
        # Unknown format - assume it's already a data URL or will fail gracefully
        return image_url
    
    def _make_request(
        self,
        image_url: str,
        prompt: str,
        temperature: float = QWEN_TEMPERATURE,
        max_tokens: int = None,
        max_retries: int = 3,
        retry_delay: float = 2.0
    ) -> Dict:
        """
        Make a request to DeepInfra API with retry logic.
        
        Args:
            image_url: URL to the image (file path, HTTP URL, or data URL)
            prompt: Prompt text
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            max_retries: Maximum number of retry attempts
            retry_delay: Initial delay between retries (exponential backoff)
            
        Returns:
            API response dict
            
        Raises:
            requests.HTTPError: If all retries fail
        """
        # Normalize image URL (convert file path to data URL if needed)
        normalized_url = self._normalize_image_url(image_url)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": temperature,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": normalized_url}
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]
        }
        
        last_error = None
        for attempt in range(max_retries):
            try:
                # Add small delay before request to avoid rate limiting
                if attempt == 0:
                    time.sleep(API_REQUEST_DELAY)
                
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=120
                )
                
                # Check for rate limiting (429) or server errors (5xx)
                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", retry_delay * (2 ** attempt)))
                    if attempt < max_retries - 1:
                        logger.warning(
                            f"Rate limited (429). Retrying after {retry_after}s "
                            f"(attempt {attempt + 1}/{max_retries})"
                        )
                        time.sleep(retry_after)
                        continue
                
                elif response.status_code >= 500:
                    # Server error - log response body for debugging
                    try:
                        error_body = response.text[:300]
                        logger.warning(
                            f"Server error {response.status_code}. Response: {error_body}"
                        )
                    except:
                        pass
                    
                    # Server error - retry with exponential backoff
                    if attempt < max_retries - 1:
                        delay = retry_delay * (2 ** attempt)
                        logger.warning(
                            f"Retrying after {delay:.1f}s (attempt {attempt + 1}/{max_retries})"
                        )
                        time.sleep(delay)
                        continue
                
                # Success or non-retryable error
                response.raise_for_status()
                return response.json()
                
            except requests.exceptions.RequestException as e:
                last_error = e
                if attempt < max_retries - 1:
                    delay = retry_delay * (2 ** attempt)
                    logger.warning(
                        f"Request failed: {e}. Retrying after {delay:.1f}s "
                        f"(attempt {attempt + 1}/{max_retries})"
                    )
                    time.sleep(delay)
                else:
                    # Log more details on final failure
                    logger.error(f"All {max_retries} retry attempts failed. Last error: {e}")
                    if hasattr(e, 'response') and e.response is not None:
                        try:
                            error_body = e.response.text[:500]
                            logger.error(f"Response body: {error_body}")
                        except:
                            pass
                    raise
        
        # If we get here, all retries failed
        if last_error:
            raise last_error
        raise requests.HTTPError(f"Request failed after {max_retries} attempts")
    
    def _make_text_request(
        self,
        prompt: str,
        temperature: float = QWEN_TEMPERATURE,
        max_tokens: int = None,
        max_retries: int = 3,
        retry_delay: float = 2.0
    ) -> Dict:
        """
        Make a text-only request (no image) to DeepInfra API with retry logic.
        
        Args:
            prompt: Prompt text
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            max_retries: Maximum number of retry attempts
            retry_delay: Initial delay between retries (exponential backoff)
            
        Returns:
            API response dict
            
        Raises:
            requests.HTTPError: If all retries fail
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": temperature,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }
        
        last_error = None
        for attempt in range(max_retries):
            try:
                # Add small delay before request to avoid rate limiting
                if attempt == 0:
                    time.sleep(API_REQUEST_DELAY)
                
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=120
                )
                
                # Check for rate limiting (429) or server errors (5xx)
                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", retry_delay * (2 ** attempt)))
                    if attempt < max_retries - 1:
                        logger.warning(
                            f"Rate limited (429). Retrying after {retry_after}s "
                            f"(attempt {attempt + 1}/{max_retries})"
                        )
                        time.sleep(retry_after)
                        continue
                
                elif response.status_code >= 500:
                    # Server error - retry with exponential backoff
                    if attempt < max_retries - 1:
                        delay = retry_delay * (2 ** attempt)
                        logger.warning(
                            f"Server error {response.status_code}. Retrying after {delay:.1f}s "
                            f"(attempt {attempt + 1}/{max_retries})"
                        )
                        time.sleep(delay)
                        continue
                
                # Success or non-retryable error
                response.raise_for_status()
                return response.json()
                
            except requests.exceptions.RequestException as e:
                last_error = e
                if attempt < max_retries - 1:
                    delay = retry_delay * (2 ** attempt)
                    logger.warning(
                        f"Request failed: {e}. Retrying after {delay:.1f}s "
                        f"(attempt {attempt + 1}/{max_retries})"
                    )
                    time.sleep(delay)
                else:
                    logger.error(f"All {max_retries} retry attempts failed. Last error: {e}")
                    raise
        
        # If we get here, all retries failed
        if last_error:
            raise last_error
        raise requests.HTTPError(f"Request failed after {max_retries} attempts")
    
    def generate_concepts(
        self,
        image_url: str,
        question: str,
        answer: str,
        exclude: Optional[List[str]] = None,
        domain_priors: Optional[List[str]] = None
    ) -> List[Dict]:
        """
        Generate candidate clinical concepts WITH bounding boxes for explanation.
        
        This is the Actor-Based Grounding approach where Qwen provides both
        the concept name AND its spatial location, ensuring internal consistency.
        
        Args:
            image_url: URL to the radiology image
            question: Original question
            answer: The frozen VLM's answer
            exclude: Concepts to exclude (already tried/failed)
            domain_priors: Anatomical concepts relevant to the question
            
        Returns:
            List of dicts with 'concept' and 'box' (normalized 0-1000 coords)
        """
        exclude = exclude or []
        exclude_str = ""
        if exclude:
            exclude_str = f"\n\nEXCLUDE these concepts (already tried): {', '.join(exclude)}"
        
        # Add domain priors if available
        priors_str = ""
        if domain_priors:
            priors_str = f"\n\nFOCUS ON: {', '.join(domain_priors)}"
        
        prompt = f"""Annotate this medical image for explainability research.

Question: "{question}"
Answer: "{answer}"{priors_str}

Output 5-7 anatomical structures with COMPLETE bounding boxes that fully contain each structure.

FORMAT (strictly follow):
StructureName [ymin, xmin, ymax, xmax]

Coordinates: 0-1000 scale. Top-left=(0,0), Bottom-right=(1000,1000).

CRITICAL RULES:
1. Boxes must be LARGE ENOUGH to fully contain the structure
2. Minimum box size: at least 100 units in both dimensions
3. For any structure, ensure box margins are generous (add 50+ units padding)
4. If the image is a brain scan: include ventricles, hemispheres, brainstem, etc.
5. If the image is chest/thorax: include heart, lungs, mediastinum, aorta, etc.
6. If the image is abdomen: include kidneys, liver, bowel, spine, etc.
7. Question-relevant structures FIRST with generous box margins

OUTPUT NOW (no explanations, just structure + box per line):
{exclude_str}"""

        response = self._make_request(image_url, prompt, temperature=0.0, max_tokens=400)
        text = response["choices"][0]["message"]["content"]
        
        # Parse concepts with boxes from response
        concepts_with_boxes = []
        
        # Pattern handles: "1. Name [coords]", "Name [coords]", "**Name** [coords]", "Name: [coords]"
        box_pattern = re.compile(
            r'^\d*\.?\s*\*?\*?([A-Za-z][A-Za-z\s\-\'/]+?)\*?\*?\s*:?\s*\[(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\]',
            re.MULTILINE
        )
        
        for match in box_pattern.finditer(text):
            concept_name = match.group(1).strip()
            # Coordinates in [ymin, xmin, ymax, xmax] format from Qwen
            ymin, xmin, ymax, xmax = int(match.group(2)), int(match.group(3)), int(match.group(4)), int(match.group(5))
            
            # Clamp coordinates to 0-1000 range (more lenient than strict rejection)
            ymin = max(0, min(ymin, 1000))
            xmin = max(0, min(xmin, 1000))
            ymax = max(0, min(ymax, 1000))
            xmax = max(0, min(xmax, 1000))
            
            # Validate basic geometry (min < max)
            if ymin < ymax and xmin < xmax:
                # Skip excluded concepts
                if not any(exc.lower() in concept_name.lower() for exc in exclude):
                    concepts_with_boxes.append({
                        "concept": concept_name,
                        "box_normalized": [ymin, xmin, ymax, xmax],  # Keep original format
                        "box": [xmin, ymin, xmax, ymax],  # Convert to [x1, y1, x2, y2] for downstream
                    })
            else:
                logger.warning(f"Invalid box geometry for '{concept_name}': [{ymin}, {xmin}, {ymax}, {xmax}]")
        
        # Deduplicate while preserving order
        seen = set()
        unique_concepts = []
        for c in concepts_with_boxes:
            c_lower = c["concept"].lower()
            if c_lower not in seen:
                seen.add(c_lower)
                unique_concepts.append(c)
        
        logger.info(f"Actor generated {len(unique_concepts)} concepts with boxes")
        for c in unique_concepts[:5]:
            logger.info(f"  - {c['concept']}: {c['box']}")
        
        # Fallback: If no boxes parsed, try legacy text-only parsing
        if not unique_concepts:
            logger.warning("No boxes parsed from Actor response. Falling back to text-only mode.")
            unique_concepts = self._parse_concepts_text_only(text, exclude)
        
        return unique_concepts[:12]  # Cap at 12
    
    def _parse_concepts_text_only(self, text: str, exclude: List[str]) -> List[Dict]:
        """Fallback parser for when Qwen doesn't provide boxes."""
        concepts = []
        for line in text.strip().split("\n"):
            line = line.strip()
            if not line or len(line) < 3:
                continue
            if any(x in line.lower() for x in ['here is', 'list of', 'concepts that', 'following', 'based on']):
                continue
            # Remove markdown and numbering
            line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
            line = re.sub(r"\*(.+?)\*", r"\1", line)
            line = re.sub(r"^[\d\.\-\*\•]+\s*", "", line)
            # Remove any trailing box notation that wasn't parsed
            line = re.sub(r'\s*\[[\d\s,]+\]\s*$', '', line)
            line = line.strip()
            if line and len(line) > 2:
                if not any(exc.lower() in line.lower() for exc in exclude):
                    concepts.append({"concept": line, "box": None, "box_normalized": None})
        # Deduplicate
        seen = set()
        unique = []
        for c in concepts:
            if c["concept"].lower() not in seen:
                seen.add(c["concept"].lower())
                unique.append(c)
        return unique
    
    def propose_replacements(
        self,
        image_url: str,
        question: str,
        answer: str,
        failed_concepts: List[Dict],
        already_tried: List[str]
    ) -> List[str]:
        """
        DEPRECATED: Free-form replacement generation is disabled.
        
        Actor now only generates initial concepts. All replacements are
        ontology-driven via the deterministic repair policy in actor_critic.py.
        
        This method is kept for API compatibility but returns an empty list.
        
        Args:
            image_url: URL to the radiology image
            question: Original question
            answer: The frozen VLM's answer
            failed_concepts: List of failed concept dicts with reason
            already_tried: All concepts already tried
            
        Returns:
            Empty list (replacements are now ontology-driven)
        """
        logger.info(
            "propose_replacements called but is deprecated - "
            "replacements are now ontology-driven via deterministic repair policy"
        )
        return []
    
    def generate_cot_explanation(
        self,
        image_url: str,
        question: str,
        answer: str,
        verified_concepts: List[Dict],
        P0: float
    ) -> str:
        """
        Generate Grounded Chain-of-Thought explanation from verified concepts.
        
        This follows the GCoT (Grounded Chain-of-Thought) format where each
        concept mention includes its bounding box coordinates inline.
        
        Args:
            image_url: URL to the radiology image
            question: Original question
            answer: The frozen VLM's answer
            verified_concepts: List of verified concept dicts with ECUT/GCFS scores
            P0: Original prediction probability
            
        Returns:
            Grounded CoT explanation with inline bounding boxes
        """
        if not verified_concepts:
            return "No causal concept could be experimentally verified."
        
        # Build concept summary WITH bounding boxes
        concept_lines = []
        for c in verified_concepts:
            ecut = c.get("ECUT", c.get("ecut", {}))
            gcfs = c.get("GCFS", c.get("gcfs", {}))
            
            p_val = ecut.get("p", 1.0) if isinstance(ecut, dict) else 1.0
            gcfs_score = gcfs.get("GCFS", 0) if isinstance(gcfs, dict) else 0
            
            # Get bounding box (normalized or pixel)
            box = c.get("box_normalized") or c.get("box", [0, 0, 0, 0])
            box_str = f"[{int(box[0])}, {int(box[1])}, {int(box[2])}, {int(box[3])}]"
            
            concept_lines.append(
                f"- {c['concept']} {box_str}: ECUT p={p_val:.4f}, GCFS={gcfs_score:.3f}"
            )
        
        prompt = f"""Given this radiology image and the verified causal analysis:

Question: "{question}"
Answer: "{answer}"
Confidence (P0): {P0:.3f}

Verified Causal Concepts (with bounding boxes [ymin, xmin, ymax, xmax]):
{chr(10).join(concept_lines)}

Generate a Grounded Chain-of-Thought explanation following this format:

CRITICAL FORMATTING RULE:
Every time you mention a verified concept, you MUST include its bounding box coordinates 
immediately after the concept name using this exact format:
  **Concept Name `[ymin, xmin, ymax, xmax]`**

Example: "I observe the **Aortic Arch `[180, 380, 280, 520]`** shows significant widening..."

Your explanation must:
1. Start each observation by referencing the specific image region with its coordinates
2. Describe what is visually observed in that grounded region
3. Explain the causal relevance (via ECUT statistical testing)
4. Connect observations to the final answer

Use medical terminology. Be precise. Only reference the verified concepts listed above.
Do NOT mention ANY concept without its bounding box coordinates."""

        response = self._make_request(image_url, prompt, temperature=0.0, max_tokens=600)
        cot = response["choices"][0]["message"]["content"]
        
        logger.info(f"Actor generated Grounded CoT explanation ({len(cot)} chars)")
        
        return cot


# Global actor instance
_actor: Optional[QwenActor] = None


def get_actor() -> QwenActor:
    """Get or create global Qwen Actor instance."""
    global _actor
    if _actor is None:
        _actor = QwenActor()
    return _actor


@trace_call("actor_generate_concepts")
def actor_generate_concepts(
    image_url: str,
    question: str,
    answer: str,
    exclude: Optional[List[str]] = None,
    domain_priors: Optional[List[str]] = None
) -> List[str]:
    """
    Generate candidate clinical concepts using Actor (Qwen).
    
    Args:
        image_url: URL to the radiology image
        question: Original question
        answer: The frozen VLM's answer
        exclude: Concepts to exclude
        domain_priors: Anatomical concepts relevant to the question
        
    Returns:
        List of candidate concept strings
    """
    actor = get_actor()
    return actor.generate_concepts(image_url, question, answer, exclude, domain_priors)


@trace_call("actor_propose_replacements")
def actor_propose_replacements(
    image_url: str,
    question: str,
    answer: str,
    failed_concepts: List[Dict],
    already_tried: List[str]
) -> List[str]:
    """
    Propose replacement concepts for failed ones using Actor (Qwen).
    
    Args:
        image_url: URL to the radiology image
        question: Original question
        answer: The frozen VLM's answer
        failed_concepts: List of failed concepts with reasons
        already_tried: All concepts already tried
        
    Returns:
        List of new candidate concept strings
    """
    actor = get_actor()
    return actor.propose_replacements(
        image_url, question, answer, failed_concepts, already_tried
    )


@trace_call("actor_generate_cot")
def actor_generate_cot(
    image_url: str,
    question: str,
    answer: str,
    verified_concepts: List[Dict],
    P0: float
) -> str:
    """
    Generate Chain-of-Thought explanation using Actor (Qwen).
    
    Args:
        image_url: URL to the radiology image
        question: Original question
        answer: The frozen VLM's answer
        verified_concepts: List of verified concept dicts
        P0: Original prediction probability
        
    Returns:
        Natural-language CoT explanation
    """
    actor = get_actor()
    return actor.generate_cot_explanation(
        image_url, question, answer, verified_concepts, P0
    )


# Keep backward compatibility alias
def qwen_generate_concepts(image_url: str, question: str, answer: str) -> List[str]:
    """Backward compatibility wrapper for actor_generate_concepts."""
    return actor_generate_concepts(image_url, question, answer)

