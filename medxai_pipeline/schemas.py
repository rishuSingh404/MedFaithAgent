"""
MedXAI Pydantic Schemas

Data models for input/output JSON structures and tool responses.
"""

from typing import List, Dict, Optional, Any, Union
from pydantic import BaseModel, Field
from datetime import datetime


# =============================================================================
# INPUT SCHEMAS
# =============================================================================

class MedXAIInput(BaseModel):
    """Input schema for MedXAI pipeline."""
    image_url: str = Field(..., description="URL to the radiology image (VQA-RAD)")
    question: str = Field(..., description="Natural-language radiology question")


# =============================================================================
# TOOL RESPONSE SCHEMAS
# =============================================================================

class QwenScoreResponse(BaseModel):
    """Response from Qwen scoring."""
    P: float = Field(..., ge=0.0, le=1.0, description="Probability of answer")
    answer_text: str = Field(..., description="Generated answer text")


class GroundingDINOResponse(BaseModel):
    """Response from GroundingDINO detection."""
    boxes: List[List[float]] = Field(default_factory=list, description="Detected bounding boxes [x1,y1,x2,y2]")
    scores: List[float] = Field(default_factory=list, description="Confidence scores")
    labels: List[str] = Field(default_factory=list, description="Detected labels")


class SAMSegmentResponse(BaseModel):
    """Response from SAM segmentation."""
    mask: str = Field(..., description="Base64-encoded binary mask")
    area: int = Field(..., ge=0, description="Pixel count of mask area")


class EVAClipVerifyResponse(BaseModel):
    """Response from EVA-CLIP verification."""
    scores: Dict[str, float] = Field(..., description="Concept-to-score mapping")


class InpaintResponse(BaseModel):
    """Response from inpainting tool."""
    image_url: str = Field(..., description="URL/base64 of inpainted image")


class RandomBBoxResponse(BaseModel):
    """Response from random bbox generation."""
    box: List[float] = Field(..., min_length=4, max_length=4, description="[x1,y1,x2,y2]")


class JitterBoxResponse(BaseModel):
    """Response from jitter box transformation."""
    box: List[float] = Field(..., min_length=4, max_length=4, description="Jittered [x1,y1,x2,y2]")


class OntologyLookupResponse(BaseModel):
    """Response from ontology lookup."""
    ontology_id: Optional[str] = Field(None, description="SNOMED/UMLS/LOINC code")
    preferred_term: Optional[str] = Field(None, description="Preferred term name")
    source: Optional[str] = Field(None, description="Source ontology (SNOMED, UMLS, LOINC)")


# =============================================================================
# ECUT SCHEMAS
# =============================================================================

class ECUTResult(BaseModel):
    """Result from ECUT statistical test."""
    delta: float = Field(..., description="Observed effect (P0 - P_cf)")
    p: float = Field(..., ge=0.0, le=1.0, description="Empirical p-value")
    rand_deltas: List[float] = Field(..., description="K random delta values")
    P0: float = Field(..., description="Original probability")
    P_cf: float = Field(..., description="Counterfactual probability")


# =============================================================================
# GCFS SCHEMAS
# =============================================================================

class GCFSResult(BaseModel):
    """Grounded Causal Faithfulness Score components."""
    G: int = Field(..., ge=0, le=1, description="Grounding correctness (binary)")
    E: float = Field(..., ge=0.0, le=1.0, description="Explanation robustness")
    C: float = Field(..., ge=0.0, le=1.0, description="Causal necessity")
    GCFS: float = Field(..., ge=0.0, le=1.0, description="Composite score (G*E*C)")


# =============================================================================
# CONCEPT SCHEMAS
# =============================================================================

class CandidateConcept(BaseModel):
    """A candidate clinical concept before verification."""
    concept: str = Field(..., description="Concept name")
    ontology_id: Optional[str] = Field(None, description="Ontology identifier")
    preferred_term: Optional[str] = Field(None, description="Preferred term")


class GroundedConcept(BaseModel):
    """A concept after grounding with box and mask."""
    concept: str
    ontology_id: str
    preferred_term: Optional[str] = None
    box: List[float] = Field(..., description="[x1,y1,x2,y2]")
    mask: str = Field(..., description="Base64-encoded mask")
    mask_area: int = Field(..., description="Pixel area of mask")
    verify_score: float = Field(..., description="EVA-CLIP verification score")


class VerifiedConcept(BaseModel):
    """A fully verified concept with ECUT and GCFS scores."""
    concept: str = Field(..., description="Concept name")
    ontology_id: str = Field(..., description="SNOMED/UMLS/LOINC code")
    box: List[float] = Field(..., description="Bounding box [x1,y1,x2,y2]")
    mask: str = Field(..., description="Base64-encoded mask")
    ECUT: ECUTResult = Field(..., description="ECUT test results")
    GCFS: GCFSResult = Field(..., description="GCFS components and score")


# =============================================================================
# TRACE SCHEMAS
# =============================================================================

class TraceEntry(BaseModel):
    """Single entry in the execution trace."""
    time: str = Field(..., description="ISO timestamp")
    tool: str = Field(..., description="Tool name invoked")
    key: str = Field(..., description="Result key identifier")
    value: Any = Field(..., description="Result value (summary)")


# =============================================================================
# FINAL OUTPUT SCHEMA
# =============================================================================

class MedXAIOutput(BaseModel):
    """Final JSON output from MedXAI pipeline."""
    final_answer: str = Field(..., description="The final answer (yes/no or localization text)")
    P0: float = Field(..., description="Base probability score")
    verified_concepts: List[VerifiedConcept] = Field(
        default_factory=list, 
        description="List of verified causal concepts"
    )
    proposed_concepts: List[Dict] = Field(
        default_factory=list,
        description="All concepts proposed by Actor before filtering (for SFT)"
    )
    sufficient: bool = Field(..., description="Whether verified concepts are sufficient")
    iterations: int = Field(..., ge=0, le=3, description="Actor-critic iterations performed")
    trace: List[TraceEntry] = Field(..., description="Full execution trace")
    rng_seed: int = Field(..., description="RNG seed used for reproducibility")
    final_explanation: str = Field(..., description="Natural-language explanation from verified concepts only")


# =============================================================================
# ACTOR-CRITIC SCHEMAS
# =============================================================================

class ReplacementFeedback(BaseModel):
    """Feedback when a concept fails verification."""
    concept: str = Field(..., description="Failed concept")
    action: str = Field(default="replace", description="Action to take")
    reason: str = Field(..., description="Failure reason (G_fail/E_fail/C_fail)")
    suggestion: Optional[str] = Field(None, description="Suggested replacement prompt")


class ActorResponse(BaseModel):
    """Response from actor (concept generation)."""
    concepts: List[str] = Field(..., description="List of proposed concept strings")


# =============================================================================
# TOOL CALL SCHEMAS (for agent communication)
# =============================================================================

class ToolCall(BaseModel):
    """Generic tool call format."""
    tool: str = Field(..., description="Tool name")
    args: Dict[str, Any] = Field(..., description="Tool arguments")


class QwenScoreCall(ToolCall):
    """Qwen score tool call."""
    tool: str = "qwen_score"
    args: Dict[str, str]  # image_url, question


class GroundingDINOCall(ToolCall):
    """GroundingDINO tool call."""
    tool: str = "groundingdino"
    args: Dict[str, str]  # image_url, text


class SAMSegmentCall(ToolCall):
    """SAM segment tool call."""
    tool: str = "sam_segment"
    args: Dict[str, Any]  # image_url, box


class EVAClipVerifyCall(ToolCall):
    """EVA-CLIP verify tool call."""
    tool: str = "eva_clip_verify"
    args: Dict[str, Any]  # image_crop, candidate


class InpaintRemoveCall(ToolCall):
    """Inpaint remove tool call."""
    tool: str = "inpaint_remove"
    args: Dict[str, Any]  # image_url, mask, method


class RandomBBoxCall(ToolCall):
    """Random bbox tool call."""
    tool: str = "random_bbox"
    args: Dict[str, Any]  # image_url, target_area


class JitterBoxCall(ToolCall):
    """Jitter box tool call."""
    tool: str = "jitter_box"
    args: Dict[str, Any]  # box, variant


class OntologyLookupCall(ToolCall):
    """Ontology lookup tool call."""
    tool: str = "ontology_lookup"
    args: Dict[str, str]  # text

