"""
MedXAI SAM Segmentation Tool

Segment Anything Model for precise mask generation from bounding boxes.
Uses facebook/sam-vit-huge via segment-anything package.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import torch
import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from config import (
    SAM_MODEL,
    SAM_MODEL_TYPE,
    SAM_CHECKPOINT,
    DEVICE,
    MODELS_DIR,
    HF_TOKEN,
)
from schemas import SAMSegmentResponse
from utils.image_utils import load_image_from_url, mask_to_base64, compute_mask_area
from utils.tracing import trace_call
from utils.cache import cached_call

logger = logging.getLogger(__name__)


class SAMSegmenter:
    """
    Segment Anything Model for generating precise masks.
    
    Takes bounding boxes from GroundingDINO and produces
    pixel-accurate segmentation masks.
    """
    
    def __init__(
        self,
        model_type: Optional[str] = None,
        checkpoint: Optional[str] = None,
        device: str = DEVICE
    ):
        """
        Initialize SAM segmenter.
        
        Args:
            model_type: SAM model type (vit_h, vit_l, vit_b). Defaults to config value.
            checkpoint: Path to checkpoint file (downloads if not found)
            device: Device to run on
        """
        self.model_type = model_type or SAM_MODEL_TYPE
        self.checkpoint = checkpoint or str(MODELS_DIR / SAM_CHECKPOINT)
        self.device = device
        self.predictor = None
        self._loaded = False
        self._current_image = None
        
        logger.info(f"Initializing SAM: model_type={self.model_type}, checkpoint={Path(self.checkpoint).name}, device={device}")
    
    def _download_checkpoint(self):
        """Download SAM checkpoint if not present."""
        checkpoint_path = Path(self.checkpoint)
        
        if checkpoint_path.exists():
            logger.info(f"Checkpoint already exists: {checkpoint_path}")
            return
        
        logger.info(f"Downloading SAM checkpoint: {SAM_CHECKPOINT}")
        logger.info(f"  Target path: {self.checkpoint}")
        
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Map of official SAM checkpoint URLs
        url_map = {
            "sam_vit_b_01ec64.pth": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
            "sam_vit_l_0b3195.pth": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
            "sam_vit_h_4b8939.pth": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
        }
        
        filename = checkpoint_path.name
        
        if filename not in url_map:
            raise ValueError(f"Unknown SAM checkpoint: {filename}. Expected one of: {list(url_map.keys())}")
        
        # Try direct download from official SAM repo (most reliable)
        try:
            import urllib.request
            download_url = url_map[filename]
            logger.info(f"Downloading from: {download_url}")
            
            # Download with progress
            def report_progress(block_num, block_size, total_size):
                downloaded = block_num * block_size
                percent = min(downloaded / total_size * 100, 100) if total_size > 0 else 0
                if block_num % 100 == 0:  # Log every ~1MB for typical block sizes
                    logger.info(f"  Download progress: {percent:.1f}% ({downloaded/(1024*1024):.1f}/{total_size/(1024*1024):.1f} MB)")
            
            urllib.request.urlretrieve(download_url, self.checkpoint, reporthook=report_progress)
            logger.info(f"✓ Checkpoint downloaded successfully: {checkpoint_path}")
            
        except Exception as direct_error:
            logger.warning(f"Direct download failed: {direct_error}")
            
            # Fallback: try HuggingFace Hub
            try:
                from huggingface_hub import hf_hub_download
                logger.info(f"Trying HuggingFace Hub: {SAM_MODEL}/{SAM_CHECKPOINT}")
                
                hf_hub_download(
                    repo_id=SAM_MODEL,
                    filename=SAM_CHECKPOINT,
                    local_dir=str(checkpoint_path.parent),
                    token=HF_TOKEN if HF_TOKEN else None
                )
                logger.info(f"✓ Downloaded from HuggingFace Hub")
                
            except Exception as hf_error:
                logger.error(f"HuggingFace download also failed: {hf_error}")
                raise RuntimeError(
                    f"Failed to download SAM checkpoint '{filename}' from both "
                    f"official source and HuggingFace Hub. Please download manually from: {download_url}"
                ) from direct_error
    
    def _load_model(self):
        """Lazy-load the SAM model."""
        if self._loaded:
            return
        
        try:
            from segment_anything import sam_model_registry, SamPredictor
            
            # Ensure checkpoint exists
            self._download_checkpoint()
            
            # Log exactly what we're loading
            logger.info("="*60)
            logger.info("SAM Model Loading Details:")
            logger.info(f"  SAM_MODEL from config: {SAM_MODEL}")
            logger.info(f"  SAM_MODEL_TYPE from config: {SAM_MODEL_TYPE}")
            logger.info(f"  self.model_type: {self.model_type}")
            logger.info(f"  self.checkpoint: {self.checkpoint}")
            logger.info(f"  Checkpoint exists: {Path(self.checkpoint).exists()}")
            if Path(self.checkpoint).exists():
                logger.info(f"  Checkpoint size: {Path(self.checkpoint).stat().st_size / (1024*1024):.1f} MB")
            logger.info("="*60)
            
            logger.info(f"Loading SAM with model_type='{self.model_type}' from checkpoint: {Path(self.checkpoint).name}")
            
            sam = sam_model_registry[self.model_type](checkpoint=self.checkpoint)
            sam.to(device=self.device)
            
            self.predictor = SamPredictor(sam)
            self._loaded = True
            
            logger.info("✓ SAM model loaded successfully!")
            
        except ImportError:
            logger.warning("segment-anything not installed, using transformers pipeline")
            self._load_transformers_model()
        except Exception as e:
            logger.error(f"Failed to load SAM: {e}")
            logger.error(f"  model_type used: {self.model_type}")
            logger.error(f"  checkpoint used: {self.checkpoint}")
            raise
    
    def _load_transformers_model(self):
        """Alternative: load SAM via transformers."""
        from transformers import SamModel, SamProcessor
        
        logger.info(f"Loading SAM via transformers: {SAM_MODEL}")
        
        try:
            self.sam_processor = SamProcessor.from_pretrained(
                SAM_MODEL, 
                token=HF_TOKEN if HF_TOKEN else None
            )
            self.sam_model = SamModel.from_pretrained(
                SAM_MODEL, 
                token=HF_TOKEN if HF_TOKEN else None
            ).to(self.device)
            self.sam_model.eval()
            
            self._use_transformers = True
            self._loaded = True
        except Exception as e:
            logger.error(f"Failed to load SAM via transformers: {e}")
            raise
    
    def _set_image(self, image: Union[str, Image.Image, np.ndarray]) -> np.ndarray:
        """
        Set the image for segmentation.
        
        Args:
            image: Image URL, PIL Image, or numpy array
            
        Returns:
            Image as numpy array
        """
        # Load image if needed
        if isinstance(image, str):
            if image.startswith("http"):
                pil_image = load_image_from_url(image)
            else:
                pil_image = Image.open(image).convert("RGB")
            image_array = np.array(pil_image)
        elif isinstance(image, Image.Image):
            image_array = np.array(image.convert("RGB"))
        else:
            image_array = image
        
        # Set image in predictor
        if hasattr(self, '_use_transformers') and self._use_transformers:
            self._current_image_array = image_array
            self._current_pil = Image.fromarray(image_array)
        else:
            self.predictor.set_image(image_array)
        
        self._current_image = image
        return image_array
    
    def segment_box(
        self,
        image: Union[str, Image.Image, np.ndarray],
        box: List[float],
        multimask: bool = False
    ) -> SAMSegmentResponse:
        """
        Segment a region specified by bounding box.
        
        Args:
            image: Image to segment
            box: Bounding box [x1, y1, x2, y2]
            multimask: Whether to return multiple masks
            
        Returns:
            SAMSegmentResponse with mask (base64) and area
        """
        self._load_model()
        
        # Set image
        image_array = self._set_image(image)
        
        # Convert box to numpy
        box_array = np.array(box)
        
        if hasattr(self, '_use_transformers') and self._use_transformers:
            # Use transformers pipeline
            inputs = self.sam_processor(
                self._current_pil,
                input_boxes=[[box]],
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.sam_model(**inputs)
            
            masks = self.sam_processor.image_processor.post_process_masks(
                outputs.pred_masks.cpu(),
                inputs["original_sizes"].cpu(),
                inputs["reshaped_input_sizes"].cpu()
            )
            
            # Get best mask
            mask = masks[0][0][0].numpy().astype(np.uint8)
            
        else:
            # Use segment-anything predictor
            masks, scores, _ = self.predictor.predict(
                box=box_array,
                multimask_output=multimask
            )
            
            if multimask:
                # Select highest scoring mask
                best_idx = np.argmax(scores)
                mask = masks[best_idx]
            else:
                mask = masks[0]
        
        # Convert mask to binary
        mask = (mask > 0).astype(np.uint8)
        
        # Compute area
        area = compute_mask_area(mask)
        
        # Encode mask
        mask_b64 = mask_to_base64(mask)
        
        logger.info(f"SAM segmentation complete: area={area} pixels")
        
        return SAMSegmentResponse(mask=mask_b64, area=area)
    
    def segment_point(
        self,
        image: Union[str, Image.Image, np.ndarray],
        point: Tuple[int, int],
        label: int = 1
    ) -> SAMSegmentResponse:
        """
        Segment a region from a point prompt.
        
        Args:
            image: Image to segment
            point: (x, y) coordinates
            label: 1 for foreground, 0 for background
            
        Returns:
            SAMSegmentResponse with mask and area
        """
        self._load_model()
        
        # Set image
        self._set_image(image)
        
        # Predict with point
        point_coords = np.array([[point[0], point[1]]])
        point_labels = np.array([label])
        
        masks, scores, _ = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True
        )
        
        # Select best mask
        best_idx = np.argmax(scores)
        mask = (masks[best_idx] > 0).astype(np.uint8)
        
        area = compute_mask_area(mask)
        mask_b64 = mask_to_base64(mask)
        
        return SAMSegmentResponse(mask=mask_b64, area=area)


# Global segmenter instance
_segmenter: Optional[SAMSegmenter] = None


def get_segmenter() -> SAMSegmenter:
    """Get or create global SAM segmenter instance."""
    global _segmenter
    if _segmenter is None:
        _segmenter = SAMSegmenter()
    return _segmenter


@trace_call("sam_segment")
@cached_call("sam_segment")
def sam_segment(image_url: str, box: List[float]) -> Dict:
    """
    Segment a region in the image defined by bounding box.
    
    Args:
        image_url: URL to the image
        box: Bounding box [x1, y1, x2, y2]
        
    Returns:
        Dict with "mask" (base64) and "area" (pixel count)
    """
    segmenter = get_segmenter()
    result = segmenter.segment_box(image_url, box)
    return {"mask": result.mask, "area": result.area}

