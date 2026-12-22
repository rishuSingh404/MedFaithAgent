"""
MedXAI EVA-CLIP Verification Tool

Vision-language verification using EVA-CLIP for concept grounding verification.
Uses open-clip-torch with EVA02 models.
"""

import logging
from typing import Dict, List, Optional, Union

import torch
import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from config import (
    EVA_CLIP_MODEL,
    EVA_CLIP_PRETRAINED,
    DEVICE,
    VERIFY_THRESHOLD,
    BIOMED_CLIP_MODEL,
)
from schemas import EVAClipVerifyResponse
from utils.image_utils import load_image_from_url, base64_to_image, base64_to_mask, crop_image_with_box
from utils.tracing import trace_call
from utils.cache import cached_call

logger = logging.getLogger(__name__)


class EVAClipVerifier:
    """
    EVA-CLIP verifier for concept-image alignment.
    
    Verifies that detected regions actually match the claimed
    clinical concepts using vision-language similarity.
    """
    
    def __init__(
        self,
        model_name: str = EVA_CLIP_MODEL,
        pretrained: str = EVA_CLIP_PRETRAINED,
        device: str = DEVICE
    ):
        """
        Initialize EVA-CLIP verifier.
        
        Args:
            model_name: OpenCLIP model name
            pretrained: Pretrained weights identifier
            device: Device to run on
        """
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self._loaded = False
        
        logger.info(f"Initializing EVA-CLIP: {model_name} on {device}")
    
    def _load_model(self):
        """Lazy-load the EVA-CLIP model."""
        if self._loaded:
            return
        
        try:
            import open_clip
            
            logger.info(f"Loading EVA-CLIP: {self.model_name}")
            
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device=self.device
            )
            self.tokenizer = open_clip.get_tokenizer(self.model_name)
            
            self.model.eval()
            self._loaded = True
            
            logger.info("EVA-CLIP model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load EVA-CLIP: {e}")
            logger.info("Falling back to standard CLIP")
            self._load_fallback_clip()
    
    def _load_fallback_clip(self):
        """Fallback to medical BiomedCLIP instead of generic CLIP."""
        import open_clip
        
        logger.info("Loading BiomedCLIP as medical fallback verifier")
        
        # Load BiomedCLIP model (same as frozen VLM for consistency)
        self.model, self.preprocess = open_clip.create_model_from_pretrained(
            BIOMED_CLIP_MODEL,
            device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(BIOMED_CLIP_MODEL)
        
        self.model.eval()
        self._loaded = True
        logger.info("Loaded BiomedCLIP fallback model (medical verifier)")
    
    def _prepare_image(
        self,
        image: Union[str, Image.Image, np.ndarray]
    ) -> torch.Tensor:
        """
        Prepare image for CLIP.
        
        Args:
            image: Image URL, base64, PIL Image, or numpy array
            
        Returns:
            Preprocessed image tensor
        """
        if isinstance(image, str):
            if image.startswith("http"):
                pil_image = load_image_from_url(image)
            elif image.startswith("data:image"):
                # Data URL
                b64_data = image.split(",", 1)[1] if "," in image else image
                pil_image = base64_to_image(b64_data)
            elif len(image) > 500:  # Likely raw base64 (long string)
                pil_image = base64_to_image(image)
            else:
                # File path
                pil_image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image).convert("RGB")
        else:
            pil_image = image.convert("RGB")
        
        # Preprocess for CLIP
        image_tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        
        return image_tensor
    
    def verify(
        self,
        image: Union[str, Image.Image, np.ndarray],
        candidates: List[str]
    ) -> EVAClipVerifyResponse:
        """
        Verify image-concept alignment.
        
        Args:
            image: Image (crop or full) to verify
            candidates: List of concept strings to match against
            
        Returns:
            EVAClipVerifyResponse with scores dict
        """
        self._load_model()
        
        # Prepare image
        image_tensor = self._prepare_image(image)
        
        # Prepare text prompts with medical context
        text_prompts = [
            f"a medical image showing {c}" for c in candidates
        ]
        text_tokens = self.tokenizer(text_prompts).to(self.device)
        
        # Compute features
        with torch.no_grad():
            image_features = self.model.encode_image(image_tensor)
            text_features = self.model.encode_text(text_tokens)
            
            # Normalize
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            # Compute similarity
            similarity = (image_features @ text_features.T).squeeze(0)
            
            # Convert to probabilities via softmax
            probs = torch.softmax(similarity * 100, dim=-1)
        
        # Build scores dict
        scores = {
            candidate: float(prob)
            for candidate, prob in zip(candidates, probs.cpu().numpy())
        }
        
        logger.info(f"EVA-CLIP verification: {scores}")
        
        return EVAClipVerifyResponse(scores=scores)
    
    def verify_single(
        self,
        image: Union[str, Image.Image, np.ndarray],
        concept: str,
        negative_concepts: Optional[List[str]] = None
    ) -> float:
        """
        Verify a single concept against an image.
        
        Args:
            image: Image to verify
            concept: Target concept
            negative_concepts: Optional contrasting concepts
            
        Returns:
            Verification score [0, 1]
        """
        # Default negatives for medical images
        if negative_concepts is None:
            negative_concepts = [
                "normal anatomy",
                "no abnormality",
                "healthy tissue"
            ]
        
        candidates = [concept] + negative_concepts
        result = self.verify(image, candidates)
        
        return result.scores.get(concept, 0.0)
    
    def verify_with_mask(
        self,
        image: Union[str, Image.Image, np.ndarray],
        mask_b64: str,
        concept: str
    ) -> float:
        """
        Verify concept using masked region only.
        
        Args:
            image: Full image
            mask_b64: Base64-encoded mask
            concept: Concept to verify
            
        Returns:
            Verification score
        """
        # Load image
        if isinstance(image, str):
            if image.startswith("http"):
                pil_image = load_image_from_url(image)
            elif image.startswith("data:image"):
                # Data URL
                b64_data = image.split(",", 1)[1] if "," in image else image
                pil_image = base64_to_image(b64_data)
            elif len(image) > 500:
                # Likely raw base64 (long string)
                pil_image = base64_to_image(image)
            else:
                # Likely a file path
                pil_image = Image.open(image).convert("RGB")
        else:
            pil_image = image if isinstance(image, Image.Image) else Image.fromarray(image)
        
        # Load mask
        mask = base64_to_mask(mask_b64)
        
        # Get bounding box of mask
        rows = np.any(mask > 0, axis=1)
        cols = np.any(mask > 0, axis=0)
        
        if not rows.any() or not cols.any():
            return 0.0
        
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        
        # Add padding
        h, w = mask.shape
        pad = 10
        y_min = max(0, y_min - pad)
        y_max = min(h, y_max + pad)
        x_min = max(0, x_min - pad)
        x_max = min(w, x_max + pad)
        
        # Crop image
        crop = pil_image.crop((x_min, y_min, x_max, y_max))
        
        # Verify crop
        return self.verify_single(crop, concept)


# Global verifier instance
_verifier: Optional[EVAClipVerifier] = None


def get_verifier() -> EVAClipVerifier:
    """Get or create global EVA-CLIP verifier instance."""
    global _verifier
    if _verifier is None:
        _verifier = EVAClipVerifier()
    return _verifier


@trace_call("eva_clip_verify")
@cached_call("eva_clip_verify")
def eva_clip_verify(image_crop: str, candidate: List[str]) -> Dict:
    """
    Verify image-concept alignment using EVA-CLIP.
    
    Args:
        image_crop: Base64-encoded image crop or mask region
        candidate: List of concept strings to evaluate
        
    Returns:
        Dict with "scores" mapping concept to similarity score
    """
    verifier = get_verifier()
    result = verifier.verify(image_crop, candidate)
    return {"scores": result.scores}


def verify_concept_grounding(
    image_url: str,
    mask_b64: str,
    concept: str,
    threshold: float = VERIFY_THRESHOLD
) -> Dict:
    """
    Verify if a concept is correctly grounded in a masked region.
    
    Args:
        image_url: URL to the full image
        mask_b64: Base64-encoded mask
        concept: Concept to verify
        threshold: Score threshold for verification
        
    Returns:
        Dict with "score", "verified" (bool), and "G" (1 or 0)
    """
    verifier = get_verifier()
    score = verifier.verify_with_mask(image_url, mask_b64, concept)
    
    verified = score >= threshold
    G = 1 if verified else 0
    
    return {
        "score": score,
        "verified": verified,
        "G": G
    }

