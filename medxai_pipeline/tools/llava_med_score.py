"""
MedXAI LLaVA-Med Scorer

Frozen VLM for medical VQA scoring using LLaVA-Med v1.5.
This model was actually trained on VQA-RAD and achieves ~60-65% accuracy.

Key Features:
- 7B parameters (~14GB VRAM in fp16, ~6GB in 4-bit)
- Trained on VQA-RAD, SLAKE, PathVQA
- Much better accuracy than MedVLM-R1 on VQA-RAD
"""

import logging
import os
from typing import Dict, Optional
from pathlib import Path

import torch
from PIL import Image

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from config import DEVICE, HF_TOKEN, TORCH_DTYPE
from utils.image_utils import load_image_from_url, base64_to_image
from utils.tracing import trace_call

logger = logging.getLogger(__name__)

# Model configuration
LLAVA_MED_MODEL = "microsoft/llava-med-v1.5-mistral-7b"


class LLavaMedScorer:
    """
    LLaVA-Med v1.5 based scorer for medical VQA.
    
    Uses logit-based probability extraction for yes/no VQA.
    """
    
    def __init__(self, device: str = DEVICE, model_path: str = LLAVA_MED_MODEL):
        """
        Initialize LLaVA-Med scorer.
        
        Args:
            device: Device to run on (cuda/cpu)
            model_path: HuggingFace model path
        """
        self.device = device
        self.model_path = model_path
        self.model = None
        self.processor = None
        self.tokenizer = None
        self._loaded = False
        
    def _load_model(self):
        """Lazy-load the model."""
        if self._loaded:
            return
            
        logger.info(f"Loading LLaVA-Med from {self.model_path}...")
        
        try:
            from transformers import (
                LlavaForConditionalGeneration,
                AutoProcessor,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
            
            # Use 4-bit quantization to reduce memory (~6GB instead of 14GB)
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            
            self.model = LlavaForConditionalGeneration.from_pretrained(
                self.model_path,
                quantization_config=quantization_config,
                device_map="auto",
                torch_dtype=torch.float16,
                token=HF_TOKEN
            )
            
            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                token=HF_TOKEN
            )
            
            # Load tokenizer separately for newer transformers versions
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                token=HF_TOKEN
            )
            
            self._loaded = True
            logger.info("LLaVA-Med loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load LLaVA-Med: {e}")
            raise
    
    def _load_image(self, image_input) -> Image.Image:
        """Load image from various sources."""
        if isinstance(image_input, Image.Image):
            return image_input
        elif isinstance(image_input, str):
            if image_input.startswith("data:image"):
                # Base64 data URL
                return base64_to_image(image_input.split(",")[1])
            elif image_input.startswith(("http://", "https://")):
                return load_image_from_url(image_input)
            elif os.path.exists(image_input):
                return Image.open(image_input).convert("RGB")
        raise ValueError(f"Cannot load image from: {type(image_input)}")
    
    @trace_call("llava_med_score")
    def score(
        self,
        image_input,
        question: str,
        extract_probability: bool = True
    ) -> Dict:
        """
        Score an image-question pair.
        
        Args:
            image_input: Image (PIL, path, URL, or base64)
            question: VQA question
            extract_probability: If True, extract yes/no probability from logits
            
        Returns:
            Dict with 'answer_text', 'P' (probability), 'raw_output'
        """
        self._load_model()
        
        # Load image
        image = self._load_image(image_input)
        
        # Format prompt for LLaVA-Med
        prompt = f"<image>\nUSER: {question}\nASSISTANT:"
        
        # Process inputs
        inputs = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate with logits for probability extraction
        with torch.no_grad():
            if extract_probability:
                # Get first token logits for yes/no extraction
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=1,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                
                # Extract probability from first token scores
                first_token_logits = outputs.scores[0][0]  # [vocab_size]
                
                # Get token IDs for yes/no
                yes_tokens = self.tokenizer.encode("yes", add_special_tokens=False)
                no_tokens = self.tokenizer.encode("no", add_special_tokens=False)
                
                # Use first token of each
                yes_id = yes_tokens[0] if yes_tokens else None
                no_id = no_tokens[0] if no_tokens else None
                
                if yes_id is not None and no_id is not None:
                    yes_logit = first_token_logits[yes_id].item()
                    no_logit = first_token_logits[no_id].item()
                    
                    # Softmax over yes/no
                    probs = torch.softmax(
                        torch.tensor([yes_logit, no_logit]), dim=0
                    )
                    yes_prob = probs[0].item()
                    no_prob = probs[1].item()
                else:
                    yes_prob = no_prob = 0.5
                
                # Get full answer
                full_outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=50,
                    do_sample=False,
                )
            else:
                full_outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=50,
                    do_sample=False,
                )
                yes_prob = no_prob = 0.5
        
        # Decode output
        generated_ids = full_outputs[:, inputs.input_ids.shape[1]:]
        answer_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()
        
        # Determine answer and probability
        answer_lower = answer_text.lower()
        
        # Robust parsing
        import re
        is_yes = bool(re.search(r'\byes\b', answer_lower))
        is_no = bool(re.search(r'\bno\b', answer_lower))
        
        if is_yes and not is_no:
            final_answer = "yes"
            P = yes_prob if extract_probability else 1.0
        elif is_no and not is_yes:
            final_answer = "no"
            P = no_prob if extract_probability else 1.0
        else:
            # Ambiguous - fallback to logits
            if extract_probability:
                if yes_prob > no_prob:
                    final_answer = "yes (logit-derived)"
                    P = yes_prob
                else:
                    final_answer = "no (logit-derived)"
                    P = no_prob
            else:
                final_answer = answer_text[:50]
                P = 0.5
        
        logger.debug(f"LLaVA-Med score: {final_answer} (P={P:.3f})")
        
        return {
            "answer_text": final_answer,
            "P": P,
            "yes_prob": yes_prob,
            "no_prob": no_prob,
            "raw_output": answer_text,
        }


# Global scorer instance
_scorer: Optional[LLavaMedScorer] = None


def get_llava_med_scorer() -> LLavaMedScorer:
    """Get or create global LLaVA-Med scorer instance."""
    global _scorer
    if _scorer is None:
        _scorer = LLavaMedScorer()
    return _scorer


def llava_med_score(image_url: str, question: str) -> Dict:
    """
    Score an image-question pair using LLaVA-Med.
    
    This is the main API for the frozen VLM scorer.
    
    Args:
        image_url: URL/path to the image
        question: VQA question
        
    Returns:
        Dict with 'answer_text', 'P' (probability)
    """
    scorer = get_llava_med_scorer()
    return scorer.score(image_url, question)
