"""
MedXAI Tools module initialization.

Uses lazy imports to avoid circular dependency and relative import issues
when running scripts directly from the medxai directory.
"""

# Lazy imports - these will be loaded on first use
# This avoids the relative import issue with llava_med.py

__all__ = [
    "LLaVAMedTool",
    "qwen_vlm_score",
    "qwen_generate_concepts",
    "GroundingDINO",
    "SAMTool",
    "EVACLIPTool",
    "InpaintingTool",
    "random_bbox",
    "jitter_box",
    "ontology_lookup",
]


def __getattr__(name):
    """Lazy module attribute access."""
    if name == "LLaVAMedTool":
        from .llava_med import LLaVAMedTool
        return LLaVAMedTool
    elif name == "qwen_vlm_score":
        from .qwen_score import qwen_vlm_score
        return qwen_vlm_score
    elif name == "qwen_generate_concepts":
        from .qwen_actor import actor_generate_concepts as qwen_generate_concepts
        return qwen_generate_concepts
    elif name == "GroundingDINO":
        from .grounding_dino import get_detector
        return get_detector
    elif name == "SAMTool":
        from .sam_segment import sam_segment
        return sam_segment
    elif name == "EVACLIPTool":
        from .eva_clip import verify_concept_grounding
        return verify_concept_grounding
    elif name == "InpaintingTool":
        from .inpainting import inpaint_remove
        return inpaint_remove
    elif name == "random_bbox":
        from .bbox_utils import random_bbox
        return random_bbox
    elif name == "jitter_box":
        from .bbox_utils import jitter_box
        return jitter_box
    elif name == "ontology_lookup":
        from .ontology import ontology_lookup
        return ontology_lookup
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
