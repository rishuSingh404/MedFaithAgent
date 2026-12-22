"""
MedXAI Image Utilities

Functions for loading, encoding, and manipulating images and masks.
"""

import base64
import io
from typing import Tuple, Optional, Union, List
from PIL import Image
import numpy as np
import requests
import cv2


def load_image_from_url(url: str, timeout: int = 30) -> Image.Image:
    """
    Load an image from a URL.
    
    Args:
        url: URL to the image
        timeout: Request timeout in seconds
        
    Returns:
        PIL Image in RGB format
    """
    response = requests.get(url, timeout=timeout, stream=True)
    response.raise_for_status()
    image = Image.open(io.BytesIO(response.content))
    return image.convert("RGB")


def image_to_base64(image: Union[Image.Image, np.ndarray], format: str = "PNG") -> str:
    """
    Convert an image to base64 string.
    
    Args:
        image: PIL Image or numpy array
        format: Output format (PNG, JPEG, etc.)
        
    Returns:
        Base64-encoded string
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def base64_to_image(b64_string: str) -> Image.Image:
    """
    Convert base64 string back to PIL Image.
    
    Args:
        b64_string: Base64-encoded image string
        
    Returns:
        PIL Image
    """
    try:
        # Clean up the base64 string
        b64_string = b64_string.strip()
        
        # Fix padding if needed (base64 strings must be multiple of 4)
        padding_needed = (4 - len(b64_string) % 4) % 4
        if padding_needed:
            b64_string += '=' * padding_needed
        
        image_data = base64.b64decode(b64_string)
        return Image.open(io.BytesIO(image_data)).convert("RGB")
    except Exception as e:
        raise ValueError(f"base64_to_image failed: {e}. Input length: {len(b64_string)}, First 50 chars: {b64_string[:50]}") from e


def mask_to_base64(mask: np.ndarray) -> str:
    """
    Convert a binary mask (numpy array) to base64 string.
    
    Args:
        mask: Binary mask array (H, W) with values 0/1 or 0/255
        
    Returns:
        Base64-encoded PNG string
    """
    # Ensure mask is binary 0/255
    if mask.max() <= 1:
        mask = (mask * 255).astype(np.uint8)
    else:
        mask = mask.astype(np.uint8)
    
    # Convert to PIL and encode
    mask_image = Image.fromarray(mask, mode="L")
    buffer = io.BytesIO()
    mask_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def base64_to_mask(b64_string: str) -> np.ndarray:
    """
    Convert base64 string back to binary mask.
    
    Args:
        b64_string: Base64-encoded mask string
        
    Returns:
        Binary mask as numpy array (H, W) with values 0/1
    """
    try:
        # Clean up and fix padding (same as base64_to_image)
        b64_string = b64_string.strip()
        padding_needed = (4 - len(b64_string) % 4) % 4
        if padding_needed:
            b64_string += '=' * padding_needed
        
        image_data = base64.b64decode(b64_string)
        mask_image = Image.open(io.BytesIO(image_data)).convert("L")
        mask = np.array(mask_image)
        return (mask > 127).astype(np.uint8)
    except Exception as e:
        raise ValueError(f"base64_to_mask failed: {e}. Input length: {len(b64_string)}, First 50 chars: {b64_string[:50]}") from e


def crop_image_with_box(
    image: Union[Image.Image, np.ndarray], 
    box: Tuple[float, float, float, float]
) -> Image.Image:
    """
    Crop image using bounding box coordinates.
    
    Args:
        image: PIL Image or numpy array
        box: (x1, y1, x2, y2) coordinates
        
    Returns:
        Cropped PIL Image
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    x1, y1, x2, y2 = [int(coord) for coord in box]
    
    # Ensure valid bounds
    width, height = image.size
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    
    return image.crop((x1, y1, x2, y2))


def apply_mask_to_image(
    image: Union[Image.Image, np.ndarray],
    mask: np.ndarray,
    background_color: Tuple[int, int, int] = (0, 0, 0)
) -> Image.Image:
    """
    Apply mask to image, keeping only masked region visible.
    
    Args:
        image: PIL Image or numpy array
        mask: Binary mask (H, W) with 1s for regions to keep
        background_color: RGB color for background
        
    Returns:
        Masked PIL Image
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Ensure mask is 3D for broadcasting
    if mask.ndim == 2:
        mask_3d = np.stack([mask] * 3, axis=-1)
    else:
        mask_3d = mask
    
    # Create background
    background = np.full_like(image, background_color, dtype=np.uint8)
    
    # Apply mask
    result = np.where(mask_3d > 0, image, background)
    
    return Image.fromarray(result.astype(np.uint8))


def compute_mask_area(mask: np.ndarray) -> int:
    """
    Compute the area (pixel count) of a binary mask.
    
    Args:
        mask: Binary mask array
        
    Returns:
        Number of non-zero pixels
    """
    return int(np.sum(mask > 0))


def get_image_dimensions(image: Union[Image.Image, np.ndarray, str]) -> Tuple[int, int]:
    """
    Get image dimensions (width, height).
    
    Args:
        image: PIL Image, numpy array, or URL/base64 string
        
    Returns:
        (width, height) tuple
    """
    if isinstance(image, str):
        if image.startswith("http"):
            image = load_image_from_url(image)
        elif image.startswith("data:image"):
            # Data URL
            b64_data = image.split(",", 1)[1] if "," in image else image
            image = base64_to_image(b64_data)
        elif len(image) > 500:
            # Likely raw base64 (long string)
            image = base64_to_image(image)
        else:
            # File path
            image = Image.open(image).convert("RGB")
    
    if isinstance(image, np.ndarray):
        height, width = image.shape[:2]
        return width, height
    else:
        return image.size


def resize_image(
    image: Union[Image.Image, np.ndarray],
    size: Tuple[int, int],
    resample: int = Image.Resampling.BILINEAR
) -> Image.Image:
    """
    Resize image to target size.
    
    Args:
        image: PIL Image or numpy array
        size: (width, height) target size
        resample: Resampling method
        
    Returns:
        Resized PIL Image
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    return image.resize(size, resample=resample)


def create_union_mask(masks: list) -> np.ndarray:
    """
    Create union of multiple binary masks.
    
    Args:
        masks: List of binary masks (numpy arrays)
        
    Returns:
        Union mask
    """
    if not masks:
        raise ValueError("No masks provided")
    
    # Start with zeros
    union = np.zeros_like(masks[0], dtype=np.uint8)
    
    for mask in masks:
        union = np.logical_or(union, mask > 0).astype(np.uint8)
    
    return union


def invert_mask(mask: np.ndarray) -> np.ndarray:
    """
    Invert a binary mask.
    
    Args:
        mask: Binary mask array
        
    Returns:
        Inverted mask
    """
    return (1 - (mask > 0).astype(np.uint8))


def mask_to_box(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Get bounding box coordinates from a binary mask.
    
    Args:
        mask: Binary mask array
        
    Returns:
        (x1, y1, x2, y2) or None if mask is empty
    """
    rows = np.any(mask > 0, axis=1)
    cols = np.any(mask > 0, axis=0)
    
    if not rows.any() or not cols.any():
        return None
    
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    
    return int(x1), int(y1), int(x2 + 1), int(y2 + 1)


def box_to_mask(image_url: str, box: list) -> str:
    """
    Create binary mask from bounding box.
    Returns base64 encoded mask string.
    
    Args:
        image_url: URL to original image (to get dimensions)
        box: [x1, y1, x2, y2]
        
    Returns:
        Base64-encoded mask string
    """
    # Get dimensions
    width, height = get_image_dimensions(image_url)
    
    # Create empty mask
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Fill box region
    x1, y1, x2, y2 = [int(c) for c in box]
    x1 = max(0, min(x1, width))
    y1 = max(0, min(y1, height))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    
    mask[y1:y2, x1:x2] = 255
    
    return mask_to_base64(mask)


def rescale_box(
    box_normalized: List[int], 
    image_size: Tuple[int, int]
) -> List[float]:
    """
    Rescale box coordinates from 0-1000 normalized scale to actual pixels.
    
    Args:
        box_normalized: Box in [ymin, xmin, ymax, xmax] format (0-1000 scale)
        image_size: (width, height) of the target image
        
    Returns:
        Box in [x1, y1, x2, y2] format (pixel coordinates)
    """
    width, height = image_size
    ymin, xmin, ymax, xmax = box_normalized
    
    # Convert from 0-1000 to pixel coordinates
    x1 = xmin * width / 1000.0
    y1 = ymin * height / 1000.0
    x2 = xmax * width / 1000.0
    y2 = ymax * height / 1000.0
    
    # Clamp to image bounds
    x1 = max(0, min(x1, width))
    y1 = max(0, min(y1, height))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    
    return [x1, y1, x2, y2]


def expand_box(
    box: List[float],
    image_size: Tuple[int, int],
    expand_factor: float = 0.3,
    min_size: int = 100
) -> List[float]:
    """
    Expand a bounding box by a factor while respecting image bounds.
    Also enforces a minimum box size.
    
    Args:
        box: Box in [x1, y1, x2, y2] format (pixel coordinates)
        image_size: (width, height) of the image
        expand_factor: How much to expand (0.3 = 30% on each side)
        min_size: Minimum box dimension in pixels
        
    Returns:
        Expanded box in [x1, y1, x2, y2] format
    """
    width, height = image_size
    x1, y1, x2, y2 = box
    
    # Calculate current dimensions
    box_w = x2 - x1
    box_h = y2 - y1
    
    # Enforce minimum size
    if box_w < min_size:
        center_x = (x1 + x2) / 2
        x1 = center_x - min_size / 2
        x2 = center_x + min_size / 2
        box_w = min_size
    
    if box_h < min_size:
        center_y = (y1 + y2) / 2
        y1 = center_y - min_size / 2
        y2 = center_y + min_size / 2
        box_h = min_size
    
    # Expand by factor
    expand_w = box_w * expand_factor
    expand_h = box_h * expand_factor
    
    x1 = x1 - expand_w
    y1 = y1 - expand_h
    x2 = x2 + expand_w
    y2 = y2 + expand_h
    
    # Clamp to image bounds
    x1 = max(0, min(x1, width))
    y1 = max(0, min(y1, height))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    
    return [x1, y1, x2, y2]

