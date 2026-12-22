"""
MedXAI Configuration Module

Fixed constants and thresholds for the causal explanation pipeline.
Target Hardware: NVIDIA A100 40GB GPU
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# =============================================================================
# API KEYS
# =============================================================================
DEEPINFRA_KEY = os.getenv("DEEPINFRA_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
UMLS_API_KEY = os.getenv("UMLS_API_KEY")

# =============================================================================
# ECUT (Empirical Causal Utility Test) PARAMETERS
# =============================================================================
# Allow ENV override for tuning
K = int(os.getenv("ECUT_K", 10))            # Optimized: 10 (Sufficient given Dual-Path Logic)
ALPHA = float(os.getenv("ECUT_ALPHA", 0.30)) # Default: 0.30

# =============================================================================
# GCFS (Grounded Causal Faithfulness Score) THRESHOLDS
# =============================================================================
TAU_E = float(os.getenv("GCFS_TAU_E", 0.20))  # Robustness threshold
TAU_C = float(os.getenv("GCFS_TAU_C", 0.005))  # Causal threshold (relaxed: was 0.01, now 0.005 for visibility questions)
VERIFY_THRESHOLD = float(os.getenv("GCFS_VERIFY_THRESHOLD", 0.02)) # EVA-CLIP grounding threshold (lowered)

# =============================================================================
# ACTOR-CRITIC LOOP PARAMETERS
# =============================================================================
MAX_ITERS = int(os.getenv("MAX_ITERS", 2))           # Max actor-critic iterations
KEEP_K = int(os.getenv("KEEP_K", 3))                 # Top-K concepts to keep after ECUT
SOFT_ECUT_TOP_N = int(os.getenv("SOFT_ECUT_TOP_N", 5)) # Top-N concepts to select from soft ECUT
MIN_CONCEPTS = int(os.getenv("MIN_CONCEPTS", 3))       # Minimum candidate concepts
MAX_CONSECUTIVE_FAILURES = 2  # Max consecutive ECUT failures before giving up
ITERATION_TIMEOUT = 3600    # Max seconds per iteration

# =============================================================================
# TESTING MODE (Skip ECUT for faster iteration)
# =============================================================================
SKIP_ECUT = os.getenv("SKIP_ECUT", "False").lower() == "true"
TOP_CONCEPTS_BEFORE_GCFS = int(os.getenv("TOP_CONCEPTS_BEFORE_GCFS", 4))

# =============================================================================
# GROUNDING PARAMETERS
# =============================================================================
GROUNDING_THRESHOLD = float(os.getenv("GROUNDING_THRESHOLD", 0.2))
JITTER_COUNT = int(os.getenv("JITTER_COUNT", 4))  # Default: 4 (Reduced for speed)

# =============================================================================
# PROBABILITY ESTIMATION
# =============================================================================
PROB_SAMPLES = 5            # Number of samples for probability estimation
PROB_TOLERANCE = 0.05       # Tolerance for sufficiency test (±5%)

# =============================================================================
# MODEL CONFIGURATIONS
# =============================================================================

# -----------------------------------------------------------------------------
# FROZEN VLM: BiomedCLIP (Local GPU) - For VQA prediction/scoring
# https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
# This is a NON-REASONING medical vision-language model trained on PMC-15M
# (15 million biomedical figure-caption pairs from PubMed Central)
# Uses PubMedBERT text encoder + ViT image encoder
# -----------------------------------------------------------------------------
BIOMED_CLIP_MODEL = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMED_CLIP_CONTEXT_LENGTH = 256

# Legacy aliases for compatibility
LLAVA_MED_MODEL = BIOMED_CLIP_MODEL
LLAVA_MED_MAX_TOKENS = 256
LLAVA_MED_TEMPERATURE = 0.0  # Not used for CLIP, kept for compatibility

# -----------------------------------------------------------------------------
# ACTOR MODEL: Qwen2.5-VL (DeepInfra API) - For concept generation & CoT
# This is the reasoning model used by the Actor in actor-critic loop
# -----------------------------------------------------------------------------
QWEN_MODEL = "Qwen/Qwen2.5-VL-32B-Instruct"
QWEN_MAX_TOKENS = 512
QWEN_TEMPERATURE = 0.0      # Deterministic sampling

# GroundingDINO
GROUNDING_DINO_MODEL = "IDEA-Research/grounding-dino-base"

# SAM (Segment Anything Model)
# Using base model (smaller, more compatible)
SAM_MODEL = "facebook/sam-vit-base"
SAM_MODEL_TYPE = "vit_b"  # Model type for sam_model_registry (vit_h, vit_l, vit_b)
SAM_CHECKPOINT = "sam_vit_b_01ec64.pth"

# EVA-CLIP
EVA_CLIP_MODEL = "EVA02-L-14-336"
EVA_CLIP_PRETRAINED = "merged2b_s6b_b61k"  # Fixed: 'openai' not available for EVA02

# Inpainting (LaMa)
LAMA_MODEL = "lama"

# =============================================================================
# DATASET CONFIGURATION
# =============================================================================
VQA_RAD_DATASET = "flaviagiammarino/vqa-rad"

# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).parent
CACHE_DIR = PROJECT_ROOT / ".cache"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Create directories if they don't exist
CACHE_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# =============================================================================
# DEVICE CONFIGURATION (A100 40GB)
# =============================================================================
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TORCH_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# =============================================================================
# RANDOM SEED FOR REPRODUCIBILITY
# =============================================================================
DEFAULT_RNG_SEED = 42

# =============================================================================
# LOGGING
# =============================================================================
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# =============================================================================
# API ENDPOINTS
# =============================================================================
DEEPINFRA_API_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
UMLS_API_URL = "https://uts-ws.nlm.nih.gov/rest"

# =============================================================================
# API RETRY CONFIGURATION
# =============================================================================
API_MAX_RETRIES = 3              # Maximum retry attempts for API calls
API_RETRY_DELAY = 2.0            # Initial delay between retries (seconds)
API_RATE_LIMIT_DELAY = 5.0       # Delay when rate limited (seconds)
API_REQUEST_DELAY = 2.0          # Delay before each API request (prevents rate limiting)

# =============================================================================
# ONTOLOGY CONFIGURATION
# =============================================================================
SUPPORTED_ONTOLOGIES = ["SNOMED", "UMLS", "LOINC"]
ONTOLOGY_CACHE_TTL = 86400  # 24 hours in seconds
SKIP_ONTOLOGY_VALIDATION = False  # Enable ontology validation but with relaxed matching
ONTOLOGY_RELAXED = True  # Use relaxed matching (accept concepts even without perfect mapping)

# =============================================================================
# GROUNDING CONFIGURATION
# =============================================================================
USE_GROUNDING_FALLBACK = True  # Use full-image fallback if GroundingDINO fails
