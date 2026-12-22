"""
MedXAI Qwen VLM Scorer

Qwen2.5-VL-32B-Instruct via DeepInfra API for VQA scoring (Frozen VLM role).

This module provides the scoring functionality for:
1. Base prediction (P0)
2. Counterfactual scoring (P_cf) for ECUT

The same Qwen model is used as both the frozen VLM (for scoring) and the
Actor (for concept generation). This is methodologically valid because:
- Both uses are frozen inference (no model updates)
- We're explaining why Qwen answered what it did
- The agent operates independently of model internals
"""

import re
import logging
import time
import os
from typing import Dict, Optional, List, Tuple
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


class QwenVLMScorer:
    """
    Qwen2.5-VL-32B scorer for VQA predictions.
    
    This is the "Frozen VLM" in the MedXAI architecture that:
    - Provides the base prediction (P0) 
    - Scores counterfactual images for ECUT
    
    Unlike LLaVA-Med or BiomedCLIP, Qwen can output explicit confidence
    values which gives meaningful probability scores for ECUT.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Qwen VLM scorer.
        
        Args:
            api_key: DeepInfra API key (uses env var if not provided)
        """
        self.api_key = api_key or DEEPINFRA_KEY
        if not self.api_key:
            raise ValueError("DEEPINFRA_KEY not set. Please provide API key.")
        
        self.api_url = DEEPINFRA_API_URL
        self.model = QWEN_MODEL
        
        logger.info(f"Initialized QwenVLMScorer with key: {mask_api_key(self.api_key)}")
    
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
        
        # Unknown format - assume it's base64
        if len(image_url) > 1000:
            return f"data:image/png;base64,{image_url}"
        
        return image_url
    
    def _make_request(
        self,
        image_url: str,
        prompt: str,
        temperature: float = QWEN_TEMPERATURE,
        max_tokens: int = 100,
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
            "max_tokens": max_tokens,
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
        
        if last_error:
            raise last_error
        raise requests.HTTPError(f"Request failed after {max_retries} attempts")
    
    def _parse_yes_no_response(self, text: str) -> Tuple[str, float]:
        """
        Parse a yes/no response with confidence.
        
        Expected formats:
        - "yes 85" or "no 92"
        - "Yes, 85%" or "No, 92%"
        - "yes (85)" or "no (92)"
        
        Args:
            text: Raw model response
            
        Returns:
            Tuple of (answer, probability)
        """
        text = text.lower().strip()
        
        # Default values
        answer = "unknown"
        probability = 0.5
        
        # Detect answer
        if "yes" in text[:20]:
            answer = "yes"
        elif "no" in text[:20]:
            answer = "no"
        
        # Extract confidence number
        # Look for patterns like: "85", "85%", "(85)", "confidence: 85"
        patterns = [
            r'(\d+)\s*%',           # "85%"
            r'\((\d+)\)',           # "(85)"
            r'confidence[:\s]+(\d+)', # "confidence: 85"
            r'(?:yes|no)\s+(\d+)',  # "yes 85"
            r'(\d{2,3})(?:[,\.\s]|$)',  # "85" at word boundary
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                conf = int(match.group(1))
                if 0 <= conf <= 100:
                    probability = conf / 100.0
                    break
        
        # If we found an answer but no explicit confidence, infer from certainty words
        if probability == 0.5 and answer != "unknown":
            if any(word in text for word in ["definitely", "certainly", "clearly", "absolutely"]):
                probability = 0.95
            elif any(word in text for word in ["likely", "probably", "appears"]):
                probability = 0.75
            elif any(word in text for word in ["possibly", "maybe", "might"]):
                probability = 0.60
            else:
                probability = 0.80  # Default confidence for clear answer
        
        # Adjust probability based on answer
        if answer == "no":
            # Return P(yes) for consistency - lower when answer is no
            probability = 1.0 - probability
        
        logger.debug(f"Parsed: '{text[:50]}...' -> answer={answer}, P(yes)={probability:.3f}")
        
        return answer, probability
    
    def score(
        self,
        image_url: str,
        question: str
    ) -> Dict:
        """
        Score an image-question pair.
        
        Returns probability of the predicted answer (P0 for base, P_cf for counterfactual).
        
        Args:
            image_url: URL to the medical image
            question: Yes/no question to answer
            
        Returns:
            Dict with "P" (probability) and "answer_text"
        """
        # Prompt designed to get explicit yes/no with confidence
        prompt = f'''You are a medical imaging expert. Look at this image and answer the following question.

Question: {question}

IMPORTANT: You must respond with EXACTLY this format:
[answer] [confidence]

Where:
- [answer] is either "yes" or "no"
- [confidence] is a number from 0 to 100 representing your confidence percentage

Examples of valid responses:
- "yes 85"
- "no 92"
- "yes 70"

Your response (ONLY "yes" or "no" followed by a number):'''

        response = self._make_request(image_url, prompt, temperature=0.0, max_tokens=50)
        text = response["choices"][0]["message"]["content"]
        
        answer, p_yes = self._parse_yes_no_response(text)
        
        # For consistency, always return P as probability of the given answer
        if answer == "yes":
            P = p_yes
        else:
            P = 1.0 - p_yes  # P(no) = 1 - P(yes)
        
        logger.info(f"QwenVLM score: question='{question[:50]}...', answer={answer}, P={P:.3f}")
        
        return {"P": P, "answer_text": answer, "raw_response": text}
    
    def score_counterfactual(
        self,
        image_url: str,
        question: str,
        original_answer: str
    ) -> float:
        """
        Score a counterfactual image.
        
        Returns probability of the ORIGINAL answer on this modified image.
        This is used for ECUT to compute delta = P0 - P_cf.
        
        Args:
            image_url: Counterfactual (inpainted) image URL
            question: Original question
            original_answer: The original answer ("yes" or "no")
            
        Returns:
            Probability of original answer on counterfactual image
        """
        result = self.score(image_url, question)
        
        # Get P(yes) from the result
        answer = result["answer_text"]
        P = result["P"]
        
        # Calculate P(original_answer)
        original_is_yes = original_answer.lower().strip() in ["yes", "y"]
        
        if answer == "yes":
            p_yes = P
        else:
            p_yes = 1.0 - P
        
        if original_is_yes:
            p_original = p_yes
        else:
            p_original = 1.0 - p_yes
        
        logger.info(f"Counterfactual score: original='{original_answer}', P_cf={p_original:.3f}")
        
        return p_original


# Global scorer instance
_scorer: Optional[QwenVLMScorer] = None


def get_scorer() -> QwenVLMScorer:
    """Get or create global Qwen VLM scorer instance."""
    global _scorer
    if _scorer is None:
        _scorer = QwenVLMScorer()
    return _scorer


@trace_call("qwen_vlm_score")
# NOTE: Caching DISABLED for qwen_vlm_score because:
# - Each counterfactual image is unique and needs fresh scoring
# - Data URL hash collisions were causing all P_cf to return same value
# - ECUT requires accurate counterfactual scores for meaningful delta
def qwen_vlm_score(image_url: str, question: str) -> Dict:
    """
    Score an image-question pair using Qwen VLM (frozen VLM).
    
    This is the base VQA prediction used for P0 and counterfactual scoring.
    
    Args:
        image_url: URL/path to the medical image
        question: Yes/no question
        
    Returns:
        Dict with "P" (probability) and "answer_text"
    """
    scorer = get_scorer()
    result = scorer.score(image_url, question)
    return {"P": result["P"], "answer_text": result["answer_text"]}


def qwen_score_counterfactual(
    image_url: str,
    question: str,
    original_answer: str
) -> float:
    """
    Score a counterfactual image for ECUT.
    
    Args:
        image_url: Counterfactual (inpainted) image
        question: Original question
        original_answer: Original answer to compare against
        
    Returns:
        Probability of original answer on counterfactual image
    """
    scorer = get_scorer()
    return scorer.score_counterfactual(image_url, question, original_answer)


# Compatibility alias for existing code
llava_med_score = qwen_vlm_score


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Qwen VLM scorer...")
    
    scorer = QwenVLMScorer()
    
    # Test with a sample from VQA-RAD
    from datasets import load_dataset
    ds = load_dataset("flaviagiammarino/vqa-rad", split="test")
    
    # Find a yes/no question
    for sample in ds:
        answer = sample.get('answer', '').lower()
        if answer in ['yes', 'no']:
            print(f"\nQuestion: {sample['question']}")
            print(f"Expected: {answer}")
            
            # Save image temporarily
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                sample['image'].save(f.name)
                result = scorer.score(f.name, sample['question'])
                print(f"Predicted: {result['answer_text']} (P={result['P']:.3f})")
                print(f"Raw response: {result.get('raw_response', 'N/A')}")
            break
