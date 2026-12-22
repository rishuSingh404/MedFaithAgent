"""
MedXAI Dataset Collector

Collects and formats pipeline results into SFT training samples.
"""

import os
import json
import hashlib
import logging
from typing import List, Dict, Optional, Any
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class SFTDatasetCollector:
    """
    Collects pipeline results and formats them for SFT training.
    
    Dataset structure follows the format specified in sft_dataset_plan.md
    """
    
    def __init__(self, output_dir: str = "./sft_dataset"):
        """
        Initialize dataset collector.
        
        Args:
            output_dir: Directory to save dataset and images
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create images subdirectory
        self.images_dir = self.output_dir / "images"
        self.images_dir.mkdir(exist_ok=True)
        
        self.samples: List[Dict] = []
        self.metadata = {
            "created": datetime.now().isoformat(),
            "version": "1.0",
            "description": "MedXAI SFT Dataset for Actor training"
        }
    
    def format_sample(
        self,
        sample_id: str,
        image_path: str,
        question: str,
        vlm_answer: str,
        vlm_confidence: float,
        proposed_concepts: List[Dict],
        verified_concepts: List[Dict],
        rejected_concepts: List[Dict],
        critic_feedback: Dict
    ) -> Dict:
        """
        Format a single pipeline result into SFT sample structure.
        
        Args:
            sample_id: Unique identifier for this sample
            image_path: Path to the source image
            question: The VQA question
            vlm_answer: The frozen VLM's answer
            vlm_confidence: P0 confidence score
            proposed_concepts: All concepts Actor proposed
            verified_concepts: Concepts that passed ECUT/GCFS
            rejected_concepts: Concepts that failed verification
            critic_feedback: Output from Critic (failure_analysis, success_explanation, grounded_cot, training_guidance)
            
        Returns:
            Formatted sample dict ready for SFT
        """
        # Normalize boxes to 0-1000 scale for consistency
        def normalize_concept(c: Dict) -> Dict:
            box = c.get("box_normalized") or c.get("box", [0, 0, 0, 0])
            return {
                "concept": c.get("concept", "unknown"),
                "box": [int(b) for b in box]
            }
        
        def format_verified(c: Dict) -> Dict:
            box = c.get("box_normalized") or c.get("box", [0, 0, 0, 0])
            ecut = c.get("ECUT", c.get("ecut", {}))
            gcfs = c.get("GCFS", c.get("gcfs", {}))
            
            return {
                "concept": c.get("concept", "unknown"),
                "box": [int(b) for b in box],
                "ecut_p": ecut.get("p", 1.0) if isinstance(ecut, dict) else 1.0,
                "gcfs": gcfs.get("GCFS", 0) if isinstance(gcfs, dict) else 0,
                "delta_conf": ecut.get("delta", 0) if isinstance(ecut, dict) else 0
            }
        
        def format_rejected(c: Dict) -> Dict:
            box = c.get("box_normalized") or c.get("box", [0, 0, 0, 0])
            ecut = c.get("ECUT", c.get("ecut", {}))
            gcfs = c.get("GCFS", c.get("gcfs", {}))
            
            return {
                "concept": c.get("concept", "unknown"),
                "box": [int(b) for b in box],
                "ecut_p": ecut.get("p", 1.0) if isinstance(ecut, dict) else 1.0,
                "gcfs": gcfs.get("GCFS", 0) if isinstance(gcfs, dict) else 0,
                "rejection_reason": gcfs.get("failure_type", c.get("failure_type", "UNKNOWN"))
            }
        
        sample = {
            "id": sample_id,
            "image_path": str(image_path),
            
            "input": {
                "question": question,
                "vlm_answer": vlm_answer,
                "vlm_confidence": round(vlm_confidence, 4)
            },
            
            "actor_output": {
                "proposed_concepts": [normalize_concept(c) for c in proposed_concepts]
            },
            
            "critic_verification": {
                "verified": [format_verified(c) for c in verified_concepts],
                "rejected": [format_rejected(c) for c in rejected_concepts]
            },
            
            "critic_feedback": {
                "failure_analysis": critic_feedback.get("failure_analysis", ""),
                "success_explanation": critic_feedback.get("success_explanation", "")
            },
            
            "target_output": {
                "grounded_cot": critic_feedback.get("grounded_cot", ""),
                "training_guidance": critic_feedback.get("training_guidance", "")
            }
        }
        
        return sample
    
    def add_sample(self, sample: Dict):
        """Add a formatted sample to the dataset."""
        self.samples.append(sample)
        logger.info(f"Added sample {sample.get('id', 'unknown')} to dataset (total: {len(self.samples)})")
    
    def save(self, filename: str = "sft_dataset.json"):
        """Save the dataset to JSON file."""
        output_path = self.output_dir / filename
        
        dataset = {
            "metadata": self.metadata,
            "samples": self.samples
        }
        
        with open(output_path, 'w') as f:
            json.dump(dataset, f, indent=2, default=str)
        
        logger.info(f"Saved dataset with {len(self.samples)} samples to {output_path}")
        return str(output_path)
    
    def load(self, filename: str = "sft_dataset.json"):
        """Load existing dataset from JSON file."""
        input_path = self.output_dir / filename
        
        if input_path.exists():
            with open(input_path, 'r') as f:
                data = json.load(f)
            self.metadata = data.get("metadata", self.metadata)
            self.samples = data.get("samples", [])
            logger.info(f"Loaded {len(self.samples)} samples from {input_path}")
        else:
            logger.warning(f"Dataset file not found: {input_path}")
    
    def get_stats(self) -> Dict:
        """Get dataset statistics."""
        if not self.samples:
            return {"total_samples": 0}
        
        total_verified = sum(len(s["critic_verification"]["verified"]) for s in self.samples)
        total_rejected = sum(len(s["critic_verification"]["rejected"]) for s in self.samples)
        
        return {
            "total_samples": len(self.samples),
            "total_verified_concepts": total_verified,
            "total_rejected_concepts": total_rejected,
            "avg_verified_per_sample": total_verified / len(self.samples) if self.samples else 0,
            "avg_rejected_per_sample": total_rejected / len(self.samples) if self.samples else 0
        }


# Convenience function
def collect_sft_sample(
    sample_id: str,
    image_path: str,
    question: str,
    vlm_answer: str,
    vlm_confidence: float,
    proposed_concepts: List[Dict],
    verified_concepts: List[Dict],
    rejected_concepts: List[Dict],
    critic_feedback: Dict
) -> Dict:
    """
    Format a pipeline result into SFT sample (standalone function).
    
    Use this when you don't need the full collector class.
    """
    collector = SFTDatasetCollector()
    return collector.format_sample(
        sample_id=sample_id,
        image_path=image_path,
        question=question,
        vlm_answer=vlm_answer,
        vlm_confidence=vlm_confidence,
        proposed_concepts=proposed_concepts,
        verified_concepts=verified_concepts,
        rejected_concepts=rejected_concepts,
        critic_feedback=critic_feedback
    )
