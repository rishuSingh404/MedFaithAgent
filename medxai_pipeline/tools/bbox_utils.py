"""
MedXAI Bounding Box Utilities

Random bbox generation and jitter transforms for ECUT and robustness testing.
"""

import logging
import math
from typing import List, Tuple, Optional

import numpy as np

import sys
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from config import JITTER_COUNT, DEFAULT_RNG_SEED
from schemas import RandomBBoxResponse, JitterBoxResponse
from utils.image_utils import load_image_from_url, get_image_dimensions
from utils.tracing import trace_call

logger = logging.getLogger(__name__)

# Global RNG for reproducibility
_rng: Optional[np.random.Generator] = None


def set_rng_seed(seed: int) -> None:
    """
    Set the random seed for bbox operations.
    
    Args:
        seed: Random seed value
    """
    global _rng
    _rng = np.random.default_rng(seed)
    logger.info(f"BBox RNG seed set to: {seed}")


def get_rng() -> np.random.Generator:
    """Get the random generator, initializing if needed."""
    global _rng
    if _rng is None:
        _rng = np.random.default_rng(DEFAULT_RNG_SEED)
    return _rng


@trace_call("random_bbox")
def random_bbox(
    image_url: str,
    target_area: int,
    tolerance: float = 0.1
) -> dict:
    """
    Generate a random bounding box with approximately target area.
    
    Args:
        image_url: URL to the image (for dimensions)
        target_area: Target pixel area for the box
        tolerance: Allowed deviation from target (±10% by default)
        
    Returns:
        Dict with "box" [x1, y1, x2, y2]
    """
    rng = get_rng()
    
    # Get image dimensions
    width, height = get_image_dimensions(image_url)
    
    # Calculate box dimensions to match target area (±tolerance)
    min_area = target_area * (1 - tolerance)
    max_area = target_area * (1 + tolerance)
    
    # Random aspect ratio between 0.5 and 2.0
    aspect_ratio = rng.uniform(0.5, 2.0)
    
    # Calculate dimensions from area and aspect ratio
    # area = w * h, aspect = w/h
    # h = sqrt(area / aspect), w = aspect * h
    target_h = math.sqrt(target_area / aspect_ratio)
    target_w = aspect_ratio * target_h
    
    # Clamp to image bounds
    box_w = min(max(int(target_w), 10), width - 1)
    box_h = min(max(int(target_h), 10), height - 1)
    
    # Random position
    max_x = width - box_w
    max_y = height - box_h
    
    x1 = rng.integers(0, max(1, max_x))
    y1 = rng.integers(0, max(1, max_y))
    x2 = x1 + box_w
    y2 = y1 + box_h
    
    box = [float(x1), float(y1), float(x2), float(y2)]
    
    actual_area = box_w * box_h
    logger.debug(f"Random bbox: {box}, area={actual_area} (target={target_area})")
    
    return {"box": box}


@trace_call("jitter_box")
def jitter_box(box: List[float], variant: int) -> dict:
    """
    Apply jitter transformation to a bounding box.
    
    Transformations include small shifts, scales, and rotations
    to test robustness of concept grounding.
    
    Args:
        box: Original box [x1, y1, x2, y2]
        variant: Jitter variant index (0 to JITTER_COUNT-1)
        
    Returns:
        Dict with "box" containing jittered coordinates
    """
    rng = get_rng()
    
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = x2 - x1
    h = y2 - y1
    
    # Define jitter types based on variant
    jitter_type = variant % 4
    intensity = (variant // 4 + 1) * 0.05  # 5%, 10% intensity
    
    if jitter_type == 0:
        # Translate horizontally
        shift = w * intensity * (1 if variant % 2 == 0 else -1)
        cx += shift
    
    elif jitter_type == 1:
        # Translate vertically
        shift = h * intensity * (1 if variant % 2 == 0 else -1)
        cy += shift
    
    elif jitter_type == 2:
        # Scale uniformly
        scale = 1 + intensity * (1 if variant % 2 == 0 else -1)
        w *= scale
        h *= scale
    
    elif jitter_type == 3:
        # Scale non-uniformly (slight aspect ratio change)
        scale_w = 1 + intensity * 0.5
        scale_h = 1 - intensity * 0.5
        if variant % 2 == 1:
            scale_w, scale_h = scale_h, scale_w
        w *= scale_w
        h *= scale_h
    
    # Reconstruct box
    new_x1 = cx - w / 2
    new_y1 = cy - h / 2
    new_x2 = cx + w / 2
    new_y2 = cy + h / 2
    
    # Ensure non-negative coordinates
    new_x1 = max(0, new_x1)
    new_y1 = max(0, new_y1)
    
    jittered = [float(new_x1), float(new_y1), float(new_x2), float(new_y2)]
    
    logger.debug(f"Jitter variant {variant}: {box} -> {jittered}")
    
    return {"box": jittered}


def generate_all_jitters(box: List[float]) -> List[List[float]]:
    """
    Generate all jitter variants for a box.
    
    Args:
        box: Original bounding box
        
    Returns:
        List of jittered boxes
    """
    jittered_boxes = []
    for i in range(JITTER_COUNT):
        result = jitter_box(box, i)
        jittered_boxes.append(result["box"])
    return jittered_boxes


def box_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate Intersection over Union (IoU) between two boxes.
    
    Args:
        box1: First box [x1, y1, x2, y2]
        box2: Second box [x1, y1, x2, y2]
        
    Returns:
        IoU value [0, 1]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    # Intersection area
    inter_width = max(0, x2 - x1)
    inter_height = max(0, y2 - y1)
    intersection = inter_width * inter_height
    
    # Union area
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    if union <= 0:
        return 0.0
    
    return intersection / union


def box_area(box: List[float]) -> float:
    """
    Calculate area of a bounding box.
    
    Args:
        box: Box [x1, y1, x2, y2]
        
    Returns:
        Area in pixels
    """
    return max(0, (box[2] - box[0]) * (box[3] - box[1]))


def clip_box_to_image(
    box: List[float],
    image_width: int,
    image_height: int
) -> List[float]:
    """
    Clip box coordinates to image bounds.
    
    Args:
        box: Box [x1, y1, x2, y2]
        image_width: Image width
        image_height: Image height
        
    Returns:
        Clipped box
    """
    x1 = max(0, min(box[0], image_width - 1))
    y1 = max(0, min(box[1], image_height - 1))
    x2 = max(x1 + 1, min(box[2], image_width))
    y2 = max(y1 + 1, min(box[3], image_height))
    
    return [float(x1), float(y1), float(x2), float(y2)]

