"""
MedXAI Inpainting Tool

Counterfactual image generation via inpainting.
Primary: LaMa (simple-lama-inpainting)
Fallback: Stable Diffusion Inpainting
"""

import logging
import io
import base64
import tempfile
from typing import Dict, Optional, Union
from pathlib import Path

import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from config import (
    DEVICE,
    CACHE_DIR,
)
from schemas import InpaintResponse
from utils.image_utils import (
    load_image_from_url,
    base64_to_image,
    base64_to_mask,
    image_to_base64,
)
from utils.tracing import trace_call
from utils.cache import cached_call

logger = logging.getLogger(__name__)


class LamaInpainter:
    """
    LaMa-based inpainter for counterfactual generation.
    
    Removes regions from images for causal intervention testing.
    """
    
    def __init__(self, device: str = DEVICE):
        """
        Initialize LaMa inpainter.
        
        Args:
            device: Device to run on
        """
        self.device = device
        self.model = None
        self._loaded = False
        self._use_simple_lama = True
        self._use_simple_fallback = False
        
        logger.info(f"Initializing LaMa inpainter on {device}")
    
    def _load_model(self):
        """Lazy-load the inpainting model."""
        if self._loaded:
            return
        
        try:
            # Try simple-lama-inpainting first
            from simple_lama_inpainting import SimpleLama
            
            logger.info("Loading SimpleLama model")
            self.model = SimpleLama()
            self._use_simple_lama = True
            self._loaded = True
            
            logger.info("SimpleLama model loaded successfully")
            
        except (ImportError, Exception) as e:
            logger.warning(f"simple-lama-inpainting load failed ({e}), trying diffusers")
            try:
                self._load_diffusers_model()
            except (ImportError, Exception) as e:
                logger.warning(f"diffusers load failed ({e}), using simple fallback")
                self._load_simple_fallback()
    
    def _load_diffusers_model(self):
        """Fallback to Stable Diffusion inpainting."""
        import torch
        from diffusers import StableDiffusionInpaintPipeline
        
        logger.info("Loading Stable Diffusion inpainting model")
        
        self.model = StableDiffusionInpaintPipeline.from_pretrained(
            "runwayml/stable-diffusion-inpainting",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            safety_checker=None,  # Disable NSFW filter for medical images
            requires_safety_checker=False
        ).to(self.device)
        
        self._use_simple_lama = False
        self._use_simple_fallback = False
        self._loaded = True
        
        logger.info("SD Inpainting model loaded (NSFW filter disabled for medical images)")
    
    def _load_simple_fallback(self):
        """Simple fallback using basic image processing (no model needed)."""
        logger.info("Using simple inpainting fallback (no model)")
        self.model = None
        self._use_simple_lama = False
        self._use_simple_fallback = True
        self._loaded = True
    
    def cpu_deletion_baseline(
        self,
        image: Union[Image.Image, np.ndarray],
        mask: np.ndarray
    ) -> Image.Image:
        """
        CPU-friendly deterministic counterfactual via occlusion/blur.
        
        This is the preferred method for ECUT/GCFS on CPU for reproducibility.
        Uses Gaussian blur to occlude masked regions, which is:
        - Deterministic (same input -> same output)
        - Fast (no model needed)
        - Stable (no convergence issues)
        
        Args:
            image: PIL Image or numpy array
            mask: Binary numpy mask (1s indicate regions to occlude)
            
        Returns:
            PIL Image with masked region blurred
        """
        import cv2
        
        # Convert to numpy
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image.copy()
        
        # Ensure mask is correct shape
        if mask.shape[:2] != img_array.shape[:2]:
            mask_pil = Image.fromarray((mask * 255).astype(np.uint8))
            mask_pil = mask_pil.resize((img_array.shape[1], img_array.shape[0]), Image.Resampling.NEAREST)
            mask = np.array(mask_pil) > 127
        
        # Apply Gaussian blur to entire image
        blurred = cv2.GaussianBlur(img_array, (51, 51), 0)
        
        # Replace masked region with blurred version
        img_array[mask > 0] = blurred[mask > 0]
        
        return Image.fromarray(img_array)
    
    def black_box_removal(
        self,
        image: Union[Image.Image, np.ndarray],
        mask: np.ndarray,
        fill_value: int = 0  # 0 = black, 128 = gray, 255 = white
    ) -> Image.Image:
        """
        Remove masked region by filling with solid color (black box).
        
        This is the recommended method for ECUT counterfactuals because:
        - Makes the removal highly visible to the VLM
        - Deterministic (same input -> same output)
        - Fast (no model needed)
        - Forces VLM to not use that region
        
        Args:
            image: PIL Image or numpy array
            mask: Binary numpy mask (1s indicate regions to remove)
            fill_value: Value to fill (0=black, 128=gray, 255=white)
            
        Returns:
            PIL Image with masked region filled with solid color
        """
        # Convert to numpy
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image.copy()
        
        # Ensure mask is correct shape
        if mask.shape[:2] != img_array.shape[:2]:
            mask_pil = Image.fromarray((mask * 255).astype(np.uint8))
            mask_pil = mask_pil.resize((img_array.shape[1], img_array.shape[0]), Image.Resampling.NEAREST)
            mask = np.array(mask_pil) > 127
        
        # Fill masked region with solid color
        img_array[mask > 0] = fill_value
        
        return Image.fromarray(img_array)
    
    def inpaint(
        self,
        image: Union[str, Image.Image, np.ndarray],
        mask: Union[str, np.ndarray],
        prompt: str = "realistic background, medical image",
        use_cpu_baseline: bool = None
    ) -> Image.Image:
        """
        Inpaint (remove) a masked region from an image.
        
        Args:
            image: Original image
            mask: Binary mask (1s indicate regions to remove)
            prompt: Text prompt for SD inpainting (ignored for LaMa)
            use_cpu_baseline: If True, use deterministic CPU blur baseline.
                            If None, auto-detect (True for CPU device, False for GPU)
            
        Returns:
            Inpainted PIL Image
        """
        # Auto-detect CPU baseline mode
        if use_cpu_baseline is None:
            use_cpu_baseline = (self.device == "cpu")
        
        self._load_model()
        
        # Load image
        if isinstance(image, str):
            if image.startswith("http"):
                pil_image = load_image_from_url(image)
            elif len(image) > 1000:  # base64
                pil_image = base64_to_image(image)
            else:
                pil_image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image).convert("RGB")
        else:
            pil_image = image.convert("RGB")
        
        # Load mask
        if isinstance(mask, str):
            mask_array = base64_to_mask(mask)
        else:
            mask_array = mask
        
        # Ensure mask is correct shape
        if mask_array.shape != (pil_image.height, pil_image.width):
            # Resize mask to match image
            mask_pil = Image.fromarray((mask_array * 255).astype(np.uint8))
            mask_pil = mask_pil.resize(pil_image.size, Image.Resampling.NEAREST)
            mask_array = np.array(mask_pil) > 127
        
        # Use CPU deletion baseline if requested (for deterministic ECUT/GCFS on CPU)
        if use_cpu_baseline:
            logger.info("Using CPU deletion baseline (deterministic blur)")
            return self.cpu_deletion_baseline(pil_image, mask_array)
        
        if self._use_simple_lama:
            # SimpleLama expects mask with 255 for inpaint regions
            mask_image = Image.fromarray((mask_array * 255).astype(np.uint8))
            result = self.model(pil_image, mask_image)
        elif self._use_simple_fallback:
            # Simple fallback: use cv2 inpainting or mean fill
            import cv2
            
            # Convert to numpy
            img_array = np.array(pil_image)
            mask_uint8 = (mask_array * 255).astype(np.uint8)
            
            try:
                # Try cv2.inpaint (fast, no model needed)
                result_array = cv2.inpaint(img_array, mask_uint8, 3, cv2.INPAINT_TELEA)
                result = Image.fromarray(result_array)
            except Exception as e:
                logger.warning(f"cv2.inpaint failed: {e}, using mean fill")
                # Fallback: fill with mean color of surrounding region
                img_array_copy = img_array.copy()
                # Dilate mask to get surrounding region
                kernel = np.ones((5, 5), np.uint8)
                dilated = cv2.dilate(mask_uint8, kernel, iterations=2)
                surround = (dilated > 0) & (mask_uint8 == 0)
                
                if np.any(surround):
                    mean_color = img_array[surround].mean(axis=0).astype(np.uint8)
                else:
                    mean_color = img_array.mean(axis=(0, 1)).astype(np.uint8)
                
                img_array_copy[mask_array] = mean_color
                result = Image.fromarray(img_array_copy)
        else:
            # SD Inpainting
            mask_image = Image.fromarray((mask_array * 255).astype(np.uint8))
            result = self.model(
                prompt=prompt,
                image=pil_image,
                mask_image=mask_image,
                num_inference_steps=30,
                guidance_scale=7.5
            ).images[0]
        
        logger.info("Inpainting completed successfully")
        
        return result
    
    def inpaint_to_base64(
        self,
        image: Union[str, Image.Image, np.ndarray],
        mask: Union[str, np.ndarray],
        prompt: str = "realistic background, medical image",
        use_cpu_baseline: bool = None
    ) -> str:
        """
        Inpaint and return as base64 string.
        
        Args:
            image: Original image
            mask: Binary mask
            prompt: Text prompt for SD (ignored for LaMa)
            use_cpu_baseline: If True, use deterministic CPU blur baseline
            
        Returns:
            Base64-encoded inpainted image
        """
        result = self.inpaint(image, mask, prompt, use_cpu_baseline=use_cpu_baseline)
        return image_to_base64(result)


# Global inpainter instance
_inpainter: Optional[LamaInpainter] = None


def get_inpainter() -> LamaInpainter:
    """Get or create global inpainter instance."""
    global _inpainter
    if _inpainter is None:
        _inpainter = LamaInpainter()
    return _inpainter


@trace_call("inpaint_remove")
@cached_call("inpaint_remove")
def inpaint_remove(
    image_url: str,
    mask: str,
    method: str = "blackbox",
    force_blur: bool = False
) -> Dict:
    """
    Remove a region from image via counterfactual intervention.
    
    Args:
        image_url: URL to the original image
        mask: Base64-encoded binary mask
        method: Removal method:
               - "blackbox": Fill with black (default, recommended for ECUT)
               - "blur": Gaussian blur (deterministic)
               - "lama": LAMA inpainting (smooth but VLM-resistant)
        force_blur: Deprecated, use method="blur" instead
        
    Returns:
        Dict with "image_url" containing base64 of result
    """
    inpainter = get_inpainter()
    
    # Load image and mask
    if image_url.startswith("http"):
        pil_image = load_image_from_url(image_url)
    elif len(image_url) > 1000:
        pil_image = base64_to_image(image_url)
    else:
        pil_image = Image.open(image_url).convert("RGB")
    
    mask_array = base64_to_mask(mask)
    
    # Choose removal method
    if method == "blackbox":
        result = inpainter.black_box_removal(pil_image, mask_array, fill_value=0)
    elif method == "blur" or force_blur:
        result = inpainter.cpu_deletion_baseline(pil_image, mask_array)
    else:
        # LAMA or SD inpainting
        result = inpainter.inpaint(pil_image, mask_array)
    
    result_b64 = image_to_base64(result)
    
    # Return as data URL for compatibility
    image_data_url = f"data:image/png;base64,{result_b64}"
    
    return {"image_url": image_data_url}


def create_sufficiency_image(
    image_url: str,
    masks: list,
    keep_masked: bool = True
) -> str:
    """
    Create image for sufficiency test.
    
    Args:
        image_url: Original image URL
        masks: List of base64-encoded masks for verified concepts
        keep_masked: If True, keep only masked regions; else remove them
        
    Returns:
        Base64-encoded result image
    """
    # Load image - handle both URLs and local file paths
    import os
    if os.path.exists(image_url):
        # Local file path
        pil_image = Image.open(image_url).convert("RGB")
    elif image_url.startswith("data:image"):
        # Data URL - extract base64
        b64_data = image_url.split(",", 1)[1] if "," in image_url else image_url
        pil_image = base64_to_image(b64_data)
    else:
        # HTTP URL
        pil_image = load_image_from_url(image_url)
    image_array = np.array(pil_image)
    
    # Combine masks
    combined_mask = np.zeros((pil_image.height, pil_image.width), dtype=np.uint8)
    for mask_b64 in masks:
        mask = base64_to_mask(mask_b64)
        # Resize if needed
        if mask.shape != combined_mask.shape:
            mask_pil = Image.fromarray((mask * 255).astype(np.uint8))
            mask_pil = mask_pil.resize(pil_image.size, Image.Resampling.NEAREST)
            mask = np.array(mask_pil) > 127
        combined_mask = np.logical_or(combined_mask, mask).astype(np.uint8)
    
    if keep_masked:
        # Invert mask to remove everything except verified concepts
        inpaint_mask = 1 - combined_mask
    else:
        inpaint_mask = combined_mask
    
    # Inpaint
    inpainter = get_inpainter()
    result = inpainter.inpaint(pil_image, inpaint_mask)
    
    return image_to_base64(result)

