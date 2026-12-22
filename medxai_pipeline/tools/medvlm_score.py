"""
MedXAI MedVLM-R1 Scorer

Frozen VLM for medical VQA scoring using MedVLM-R1 (Qwen2-VL-2B based).
This is a LOCAL model that runs on GPU, replacing the API-based scorer.

Key Features:
- 2B parameters (~5GB VRAM) - fits on T4/A100
- Trained on medical VQA (MRI, CT, X-ray)
- Explicit reasoning capability
- Probability extraction via logits
"""

import logging
import os
from typing import Dict, Optional, Tuple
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
MEDVLM_MODEL = "JZPeterPan/MedVLM-R1"


class MedVLMScorer:
    """
    MedVLM-R1 based scorer for medical VQA.
    
    Uses logit-based probability extraction for yes/no VQA.
    """
    
    def __init__(self, device: str = DEVICE, model_path: str = MEDVLM_MODEL):
        """
        Initialize MedVLM scorer.
        
        Args:
            device: Device to run on (cuda/cpu)
            model_path: HuggingFace model path
        """
        self.device = device
        self.model_path = model_path
        self.model = None
        self.processor = None
        self._loaded = False
        
        logger.info(f"Initializing MedVLM scorer on {device}")
    
    def _load_model(self):
        """Lazy-load the model."""
        if self._loaded:
            return
        
        try:
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
            
            logger.info(f"Loading MedVLM-R1 from {self.model_path}...")
            
            # Determine attention implementation based on GPU
            # flash_attention_2 requires Ampere+ (A100, H100)
            # T4 (Turing) needs sdpa or eager
            attn_impl = "sdpa"  # Safe default for T4
            
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0).lower()
                if "a100" in gpu_name or "h100" in gpu_name or "a10" in gpu_name:
                    try:
                        import flash_attn
                        attn_impl = "flash_attention_2"
                        logger.info("Using flash_attention_2 (Ampere+ GPU detected)")
                    except ImportError:
                        logger.info("flash_attn not installed, using sdpa")
                else:
                    logger.info(f"Using sdpa attention (GPU: {gpu_name})")
            
            # Load model with appropriate settings
            # Use float32 for maximum accuracy on high-VRAM GPUs (A100/H100)
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.float32,  # Full precision for A100
                attn_implementation=attn_impl,
                device_map="auto" if self.device == "cuda" else None,
                token=HF_TOKEN if HF_TOKEN else None,
            )
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
            
            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                token=HF_TOKEN if HF_TOKEN else None,
            )
            
            self.model.eval()
            self._loaded = True
            
            # Log memory usage
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated(0) / 1e9
                logger.info(f"MedVLM-R1 loaded. GPU memory: {allocated:.2f}GB")
            else:
                logger.info("MedVLM-R1 loaded on CPU")
                
        except Exception as e:
            logger.error(f"Failed to load MedVLM-R1: {e}")
            raise
    
    def _load_image(self, image_input) -> Image.Image:
        """Load image from various sources."""
        if isinstance(image_input, Image.Image):
            return image_input.convert("RGB")
        elif isinstance(image_input, str):
            if image_input.startswith("data:image"):
                # Data URL
                b64_data = image_input.split(",", 1)[1] if "," in image_input else image_input
                return base64_to_image(b64_data)
            elif image_input.startswith("http"):
                return load_image_from_url(image_input)
            elif os.path.exists(image_input):
                return Image.open(image_input).convert("RGB")
            elif len(image_input) > 1000:
                # Likely base64
                return base64_to_image(image_input)
        raise ValueError(f"Cannot load image from: {type(image_input)}")
    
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
        
        # Build conversation
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            }
        ]
        
        # Process inputs
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        inputs = self.processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt",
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
                yes_tokens = self.processor.tokenizer.encode("yes", add_special_tokens=False)
                no_tokens = self.processor.tokenizer.encode("no", add_special_tokens=False)
                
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
                
                # Get full answer with cleaner generation settings
                full_outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=20,  # Short answer is enough
                    do_sample=False,
                    repetition_penalty=1.2,  # Prevent stuttering
                )
            else:
                full_outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=20,
                    do_sample=False,
                    repetition_penalty=1.2,
                )
                yes_prob = no_prob = 0.5
        
        # Decode output
        generated_ids = full_outputs[:, inputs.input_ids.shape[1]:]
        answer_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()
        
        # Determine answer and probability
        answer_lower = answer_text.lower()
        
        # Robust parsing: check for "yes" or "no" as whole words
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
            # Ambiguous text output - fallback to logits if available
            if extract_probability:
                if yes_prob > no_prob:
                    final_answer = "yes (logit-derived)"
                    P = yes_prob
                else:
                    final_answer = "no (logit-derived)"
                    P = no_prob
            else:
                final_answer = answer_text[:50]  # Return raw text
                P = 0.5
        
        logger.debug(f"MedVLM score: {final_answer} (P={P:.3f})")
        
        return {
            "answer_text": final_answer,
            "P": P,
            "yes_prob": yes_prob,
            "no_prob": no_prob,
            "raw_output": answer_text,
        }


# Global scorer instance
_scorer: Optional[MedVLMScorer] = None


def get_medvlm_scorer() -> MedVLMScorer:
    """Get or create global MedVLM scorer instance."""
    global _scorer
    if _scorer is None:
        _scorer = MedVLMScorer()
    return _scorer


@trace_call("medvlm_score")
def medvlm_score(image_url: str, question: str) -> Dict:
    """
    Score an image-question pair using MedVLM-R1.
    
    This is the main API for the frozen VLM scorer.
    
    Args:
        image_url: URL/path to the image
        question: VQA question
        
    Returns:
        Dict with 'answer_text', 'P' (probability)
    """
    scorer = get_medvlm_scorer()
    return scorer.score(image_url, question)
