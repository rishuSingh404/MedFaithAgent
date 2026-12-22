"""
MedXAI Grounding Tool (OWL-ViT + GroundingDINO)

Open-vocabulary object detection for localizing clinical concepts in medical images.
Primary: OWL-ViT (Google) - Works reliably in Colab, no build issues
Fallback: GroundingDINO (IDEA-Research) - More accurate but harder to install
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
    GROUNDING_DINO_MODEL,
    GROUNDING_THRESHOLD,
    DEVICE,
    TORCH_DTYPE,
    HF_TOKEN,
)
from schemas import GroundingDINOResponse
from utils.image_utils import load_image_from_url
from utils.tracing import trace_call
from utils.cache import cached_call

logger = logging.getLogger(__name__)


class OWLViTDetector:
    """
    OWL-ViT detector for open-vocabulary object detection.
    
    More reliable than GroundingDINO in Colab environments.
    Uses google/owlvit-base-patch32 from HuggingFace.
    """
    
    def __init__(
        self,
        model_id: str = "google/owlvit-base-patch32",
        device: str = DEVICE,
        threshold: float = GROUNDING_THRESHOLD
    ):
        """
        Initialize OWL-ViT detector.
        
        Args:
            model_id: HuggingFace model ID
            device: Device to run on (cuda/cpu)
            threshold: Confidence threshold for detections
        """
        self.model_id = model_id
        self.device = device
        self.threshold = threshold
        self.model = None
        self.processor = None
        self._loaded = False
        
        logger.info(f"Initializing OWL-ViT: {model_id} on {device}")
    
    def _load_model(self):
        """Lazy-load the model."""
        if self._loaded:
            return
        
        try:
            from transformers import OwlViTProcessor, OwlViTForObjectDetection
            
            logger.info(f"Loading OWL-ViT model: {self.model_id}")
            
            self.processor = OwlViTProcessor.from_pretrained(self.model_id)
            self.model = OwlViTForObjectDetection.from_pretrained(
                self.model_id,
                torch_dtype=TORCH_DTYPE
            ).to(self.device)
            
            self.model.eval()
            self._loaded = True
            
            logger.info("OWL-ViT model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load OWL-ViT: {e}")
            self._loaded = False
            self.model = None
            raise
    
    def detect(
        self,
        image: Union[str, Image.Image, np.ndarray],
        text: str,
        threshold: Optional[float] = None
    ) -> GroundingDINOResponse:
        """
        Detect objects matching text prompt in image.
        
        Args:
            image: Image URL, PIL Image, or numpy array
            text: Text prompt describing what to detect
            threshold: Optional override for confidence threshold
            
        Returns:
            GroundingDINOResponse with boxes, scores, labels
        """
        self._load_model()
        
        # Use lower threshold for OWL-ViT (it's more conservative)
        threshold = threshold or max(0.01, self.threshold * 0.5)  # Lower threshold for better detection
        
        # Load image if needed
        if isinstance(image, str):
            if image.startswith("http"):
                image = load_image_from_url(image)
            else:
                image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # OWL-ViT expects text queries as a list
        # Try with very low threshold (OWL-ViT is conservative for medical terms)
        text_query = text.lower()  # Use lowercase for better matching
        
        # Try progressively lower thresholds
        for thresh in [0.01, 0.005, 0.001, 0.0001]:
            try:
                # Prepare inputs
                inputs = self.processor(
                    text=[[text_query]],  # Batch of 1 image, 1 query
                    images=image,
                    return_tensors="pt"
                ).to(self.device)
                
                # Run detection
                with torch.no_grad():
                    outputs = self.model(**inputs)
                
                # Post-process results
                target_sizes = torch.Tensor([image.size[::-1]]).to(self.device)  # (height, width)
                results = self.processor.post_process_object_detection(
                    outputs=outputs,
                    target_sizes=target_sizes,
                    threshold=thresh
                )
                
                if results and len(results) > 0:
                    result = results[0]
                    if result and "boxes" in result and len(result["boxes"]) > 0:
                        boxes = result["boxes"].cpu().numpy().tolist()
                        scores = result["scores"].cpu().numpy().tolist()
                        labels = [text] * len(boxes)
                        
                        # Sort by score descending
                        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                        boxes = [boxes[i] for i in sorted_indices]
                        scores = [scores[i] for i in sorted_indices]
                        labels = [labels[i] for i in sorted_indices]
                        
                        logger.info(f"OWL-ViT detected {len(boxes)} objects for '{text}' (threshold={thresh:.4f})")
                        return GroundingDINOResponse(boxes=boxes, scores=scores, labels=labels)
            except Exception as e:
                logger.debug(f"OWL-ViT threshold {thresh} failed: {e}")
                continue
        
        # No detections found - return empty (fallback will be used)
        logger.debug(f"OWL-ViT found no detections for '{text}'")
        return GroundingDINOResponse(boxes=[], scores=[], labels=[])
        
        # Sort by score descending
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        boxes = [boxes[i] for i in sorted_indices]
        scores = [scores[i] for i in sorted_indices]
        labels = [labels[i] for i in sorted_indices]
        
        logger.info(f"OWL-ViT detected {len(boxes)} objects for '{text}'")
        
        return GroundingDINOResponse(boxes=boxes, scores=scores, labels=labels)
    
    def get_top_box(
        self,
        image: Union[str, Image.Image, np.ndarray],
        text: str,
        min_score: float = GROUNDING_THRESHOLD
    ) -> Optional[Tuple[List[float], float]]:
        """
        Get the top-scoring detection box.
        
        Args:
            image: Image to search
            text: Text prompt
            min_score: Minimum score threshold
            
        Returns:
            (box, score) tuple or None if no detection above threshold
        """
        result = self.detect(image, text, threshold=min_score)
        
        if not result.boxes:
            return None
        
        # Return top box (already sorted by score)
        return result.boxes[0], result.scores[0]


class GroundingDINODetector:
    """
    GroundingDINO detector for open-vocabulary object detection.
    
    Fallback option if OWL-ViT is not preferred.
    May have installation issues in some environments.
    """
    
    def __init__(
        self,
        model_id: str = GROUNDING_DINO_MODEL,
        device: str = DEVICE,
        threshold: float = GROUNDING_THRESHOLD
    ):
        """
        Initialize GroundingDINO detector.
        
        Args:
            model_id: HuggingFace model ID
            device: Device to run on (cuda/cpu)
            threshold: Confidence threshold for detections
        """
        self.model_id = model_id
        self.device = device
        self.threshold = threshold
        self.model = None
        self.processor = None
        self._loaded = False
        
        logger.info(f"Initializing GroundingDINO: {model_id} on {device}")
    
    def _load_model(self):
        """Lazy-load the model."""
        if self._loaded:
            return
        
        try:
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            
            logger.info(f"Loading GroundingDINO model: {self.model_id}")
            
            # Try with token first
            try:
                self.processor = AutoProcessor.from_pretrained(
                    self.model_id,
                    token=HF_TOKEN if HF_TOKEN else None
                )
                self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.model_id,
                    token=HF_TOKEN if HF_TOKEN else None,
                    torch_dtype=TORCH_DTYPE
                ).to(self.device)
            except Exception as e1:
                logger.warning(f"Failed to load with HF token: {e1}")
                # Try without token
                self.processor = AutoProcessor.from_pretrained(self.model_id)
                self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                    self.model_id,
                    torch_dtype=TORCH_DTYPE
                ).to(self.device)
            
            self.model.eval()
            self._loaded = True
            
            logger.info("GroundingDINO model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load GroundingDINO: {e}")
            logger.error("GroundingDINO will be disabled. Install with: pip install groundingdino-py")
            # Set a flag to indicate model is unavailable
            self._loaded = False
            self.model = None
            raise
    
    def detect(
        self,
        image: Union[str, Image.Image, np.ndarray],
        text: str,
        threshold: Optional[float] = None
    ) -> GroundingDINOResponse:
        """
        Detect objects matching text prompt in image.
        
        Args:
            image: Image URL, PIL Image, or numpy array
            text: Text prompt describing what to detect
            threshold: Optional override for confidence threshold
            
        Returns:
            GroundingDINOResponse with boxes, scores, labels
        """
        self._load_model()
        
        threshold = threshold or self.threshold
        
        # Load image if needed
        if isinstance(image, str):
            if image.startswith("http"):
                image = load_image_from_url(image)
            else:
                image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # Prepare inputs
        inputs = self.processor(
            images=image,
            text=text,
            return_tensors="pt"
        ).to(self.device)
        
        # Run detection
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Post-process results (handle different API versions)
        results = None
        
        # Try version 1: with box_threshold (older transformers API)
        try:
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=threshold,
                text_threshold=threshold,
                target_sizes=[image.size[::-1]]  # (height, width)
            )
        except TypeError as e:
            if 'box_threshold' in str(e):
                # Try version 2: without box_threshold (newer transformers API)
                try:
                    results = self.processor.post_process_grounded_object_detection(
                        outputs,
                        inputs.input_ids,
                        text_threshold=threshold,
                        target_sizes=[image.size[::-1]]
                    )
                except Exception as e2:
                    logger.error(f"GroundingDINO API v2 failed: {e2}")
            else:
                logger.error(f"GroundingDINO post-processing failed: {e}")
        except Exception as e:
            logger.error(f"GroundingDINO post-processing failed: {e}")
        
        # If still no results, try alternative methods
        if results is None:
            try:
                if hasattr(self.processor, 'post_process_object_detection'):
                    results = self.processor.post_process_object_detection(
                        outputs,
                        target_sizes=[image.size[::-1]]
                    )
            except:
                pass
        
        # If all methods failed, return empty result
        if results is None:
            logger.error("All GroundingDINO post-processing methods failed")
            return GroundingDINOResponse(boxes=[], scores=[], labels=[])
        
        if not results:
            return GroundingDINOResponse(boxes=[], scores=[], labels=[])
        
        result = results[0]
        
        # Convert to lists - handle different result formats
        try:
            boxes = result["boxes"].cpu().numpy().tolist()
            scores = result["scores"].cpu().numpy().tolist()
            labels = result.get("labels", [])
        except KeyError as e:
            logger.error(f"GroundingDINO result format error: {e}. Available keys: {result.keys()}")
            # Try alternative key names
            boxes = result.get("boxes", result.get("box", [])).cpu().numpy().tolist() if hasattr(result.get("boxes", result.get("box", [])), "cpu") else []
            scores = result.get("scores", result.get("score", [])).cpu().numpy().tolist() if hasattr(result.get("scores", result.get("score", [])), "cpu") else []
            labels = result.get("labels", result.get("label", []))
        
        # Sort by score descending
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        boxes = [boxes[i] for i in sorted_indices]
        scores = [scores[i] for i in sorted_indices]
        labels = [labels[i] for i in sorted_indices]
        
        logger.info(f"GroundingDINO detected {len(boxes)} objects for '{text}'")
        
        return GroundingDINOResponse(boxes=boxes, scores=scores, labels=labels)
    
    def get_top_box(
        self,
        image: Union[str, Image.Image, np.ndarray],
        text: str,
        min_score: float = GROUNDING_THRESHOLD
    ) -> Optional[Tuple[List[float], float]]:
        """
        Get the top-scoring detection box.
        
        Args:
            image: Image to search
            text: Text prompt
            min_score: Minimum score threshold
            
        Returns:
            (box, score) tuple or None if no detection above threshold
        """
        result = self.detect(image, text, threshold=min_score)
        
        if not result.boxes:
            return None
        
        # Return top box (already sorted by score)
        return result.boxes[0], result.scores[0]


# Global detector instance
_detector: Optional[Union[OWLViTDetector, GroundingDINODetector]] = None
_detector_type: str = "owlvit"  # Default to OWL-ViT


def get_detector() -> Union[OWLViTDetector, GroundingDINODetector]:
    """
    Get or create global detector instance.
    
    Tries OWL-ViT first (more reliable), falls back to GroundingDINO.
    """
    global _detector, _detector_type
    
    if _detector is None:
        # Try OWL-ViT first (default)
        try:
            logger.info("Attempting to load OWL-ViT detector...")
            _detector = OWLViTDetector()
            _detector._load_model()  # Force load to check if it works
            _detector_type = "owlvit"
            logger.info("✓ Using OWL-ViT for grounding")
        except Exception as e:
            logger.warning(f"OWL-ViT failed to load: {e}")
            # Fall back to GroundingDINO
            try:
                logger.info("Falling back to GroundingDINO...")
                _detector = GroundingDINODetector()
                _detector._load_model()
                _detector_type = "groundingdino"
                logger.info("✓ Using GroundingDINO for grounding")
            except Exception as e2:
                logger.error(f"Both OWL-ViT and GroundingDINO failed: {e2}")
                raise RuntimeError("No grounding model available. Please check installation.")
    
    return _detector


@trace_call("grounding")
@cached_call("grounding")
def grounding_dino(image_url: str, text: str) -> Dict:
    """
    Detect objects matching text in image using OWL-ViT or GroundingDINO.
    
    Args:
        image_url: URL to the image
        text: Text prompt describing concept to detect
        
    Returns:
        Dict with "boxes", "scores", "labels"
    """
    detector = get_detector()
    result = detector.detect(image_url, text)
    return {
        "boxes": result.boxes,
        "scores": result.scores,
        "labels": result.labels
    }


def get_best_grounding(
    image_url: str,
    concept: str,
    min_score: float = GROUNDING_THRESHOLD
) -> Optional[Dict]:
    """
    Get the best grounding for a concept.
    
    Args:
        image_url: URL to the image
        concept: Clinical concept to ground
        min_score: Minimum detection score
        
    Returns:
        Dict with "box" and "score", or None if not found
    """
    detector = get_detector()
    result = detector.get_top_box(image_url, concept, min_score=min_score)
    
    if result is None:
        logger.warning(f"No grounding found for concept: {concept}")
        return None
    
    box, score = result
    return {"box": box, "score": score}
