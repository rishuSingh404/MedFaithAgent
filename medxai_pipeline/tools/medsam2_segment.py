"""
MedXAI MedSAM2 Segmentation Tool

Uses MedSAM2 for medical-grade segmentation with box prompts.
This replaces SAM in the Actor-Based Grounding architecture.
"""

import logging
from typing import Dict, List, Optional, Union, Tuple
from pathlib import Path

import torch
import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from config import DEVICE, TORCH_DTYPE, HF_TOKEN
from schemas import SAMSegmentResponse
from utils.image_utils import (
    load_image_from_url, 
    mask_to_base64, 
    compute_mask_area,
    get_image_dimensions,
    rescale_box
)
from utils.tracing import trace_call
from utils.cache import cached_call

logger = logging.getLogger(__name__)


class MedSAM2Segmenter:
    """
    MedSAM2-based segmentation for medical images.
    
    Uses the SAM2 architecture fine-tuned on medical imaging data.
    Accepts box prompts and returns pixel-precise masks.
    """
    
    def __init__(
        self,
        model_id: str = "facebook/sam2-hiera-tiny",  # Use SAM2 as base (MedSAM2 when available)
        device: str = DEVICE
    ):
        """
        Initialize MedSAM2 segmenter.
        
        Args:
            model_id: HuggingFace model ID
            device: Device to run on (cuda/cpu)
        """
        self.model_id = model_id
        self.device = device
        self.model = None
        self.processor = None
        self._loaded = False
        
        logger.info(f"Initializing MedSAM2: {model_id} on {device}")
    
    def _load_model(self):
        """Lazy-load the model."""
        if self._loaded:
            return
        
        try:
            from transformers import Sam2Processor, Sam2Model
            
            logger.info(f"Loading SAM2 model: {self.model_id}")
            
            self.processor = Sam2Processor.from_pretrained(
                self.model_id,
                token=HF_TOKEN if HF_TOKEN else None
            )
            self.model = Sam2Model.from_pretrained(
                self.model_id,
                torch_dtype=TORCH_DTYPE,
                token=HF_TOKEN if HF_TOKEN else None
            ).to(self.device)
            
            self.model.eval()
            self._loaded = True
            
            logger.info("SAM2 model loaded successfully")
            
        except ImportError:
            # Fallback to original SAM if SAM2 not available
            logger.warning("SAM2 not available, falling back to SAM-ViT-Base")
            self._load_sam_fallback()
        except Exception as e:
            logger.warning(f"SAM2 loading failed: {e}, falling back to SAM")
            self._load_sam_fallback()
    
    def _load_sam_fallback(self):
        """Load original SAM as fallback."""
        try:
            from transformers import SamProcessor, SamModel
            
            fallback_model = "facebook/sam-vit-base"
            logger.info(f"Loading fallback SAM model: {fallback_model}")
            
            self.processor = SamProcessor.from_pretrained(fallback_model)
            self.model = SamModel.from_pretrained(
                fallback_model,
                torch_dtype=TORCH_DTYPE
            ).to(self.device)
            
            self.model.eval()
            self._loaded = True
            self.model_id = fallback_model
            
            logger.info("SAM fallback model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load SAM fallback: {e}")
            raise RuntimeError("No segmentation model available")
    
    def segment(
        self,
        image: Union[str, Image.Image, np.ndarray],
        box: List[float],
        return_largest: bool = True
    ) -> Dict:
        """
        Segment an object using a bounding box prompt.
        
        Args:
            image: Image URL, PIL Image, or numpy array
            box: Bounding box [x1, y1, x2, y2] in pixel coordinates
            return_largest: If True, return only the largest mask
            
        Returns:
            Dict with 'mask' (base64), 'area' (pixels)
        """
        self._load_model()
        
        # Load image if needed
        if isinstance(image, str):
            if image.startswith("http"):
                image = load_image_from_url(image)
            else:
                image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Prepare inputs with box prompt
        # SAM expects boxes in [[x1, y1, x2, y2]] format
        input_boxes = [[[box[0], box[1], box[2], box[3]]]]
        
        inputs = self.processor(
            image,
            input_boxes=input_boxes,
            return_tensors="pt"
        ).to(self.device)
        
        # Convert inputs to model dtype to avoid float/half mismatch
        model_dtype = next(self.model.parameters()).dtype
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(model_dtype)
        
        # Run segmentation
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Post-process masks
        masks = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu().float(),  # Convert to float for post-processing
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu()
        )
        
        # Get the mask (handle multi-mask output)
        if masks and len(masks) > 0:
            mask_tensor = masks[0]  # First image
            if mask_tensor.dim() == 4:
                # Shape: [1, num_masks, H, W] - take first box, best mask
                mask_tensor = mask_tensor[0]
            if mask_tensor.dim() == 3:
                # Shape: [num_masks, H, W]
                if return_largest:
                    # Find mask with largest area
                    areas = [m.sum().item() for m in mask_tensor]
                    best_idx = np.argmax(areas)
                    mask = mask_tensor[best_idx].numpy()
                else:
                    # Take first mask
                    mask = mask_tensor[0].numpy()
            else:
                mask = mask_tensor.numpy()
            
            # Convert to binary mask
            mask = (mask > 0.5).astype(np.uint8)
        else:
            # Empty mask fallback
            logger.warning("SAM returned no masks, creating box-shaped mask")
            h, w = image.size[1], image.size[0]
            mask = np.zeros((h, w), dtype=np.uint8)
            x1, y1, x2, y2 = [int(c) for c in box]
            mask[y1:y2, x1:x2] = 1
        
        # Compute area
        area = int(np.sum(mask > 0))
        
        # Convert to base64
        mask_b64 = mask_to_base64(mask)
        
        logger.info(f"MedSAM2 segmentation: box={box}, area={area}")
        
        return {
            "mask": mask_b64,
            "area": area
        }


# Global segmenter instance
_segmenter: Optional[MedSAM2Segmenter] = None


def get_segmenter() -> MedSAM2Segmenter:
    """Get or create global segmenter instance."""
    global _segmenter
    if _segmenter is None:
        _segmenter = MedSAM2Segmenter()
    return _segmenter


@trace_call("medsam2_segment")
def medsam2_segment(
    image_url: str,
    box: List[float],
    box_normalized: Optional[List[int]] = None
) -> Dict:
    """
    Segment an object in the image using MedSAM2 with box prompt.
    
    Args:
        image_url: URL/path to the image
        box: Bounding box [x1, y1, x2, y2] in pixel coordinates
        box_normalized: Optional box in 0-1000 scale (will be rescaled)
        
    Returns:
        Dict with 'mask' (base64) and 'area'
    """
    # If normalized box provided, rescale to pixels
    if box_normalized is not None:
        width, height = get_image_dimensions(image_url)
        box = rescale_box(box_normalized, (width, height))
    
    segmenter = get_segmenter()
    return segmenter.segment(image_url, box)


# Alias for compatibility with existing code
def sam_segment_v2(image_url: str, box: List[float]) -> Dict:
    """Compatibility wrapper for sam_segment."""
    return medsam2_segment(image_url, box)
