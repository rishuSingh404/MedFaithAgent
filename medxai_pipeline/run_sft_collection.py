"""
MedXAI SFT Dataset Collection Script

Runs the full pipeline on VQA-RAD samples and collects SFT training data.
"""

import os
import sys
import json
import time
import tempfile
import logging
import argparse
from pathlib import Path
from datetime import datetime

# Setup paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets import load_dataset
from PIL import Image

from config import DEEPINFRA_KEY
from schemas import MedXAIInput
from orchestrator import MedXAIOrchestrator
from tools.qwen_critic import critic_generate_feedback
from tools.dataset_collector import SFTDatasetCollector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_sft_collection(
    num_samples: int = 10,
    output_dir: str = "./sft_dataset",
    start_idx: int = 0,
    skip_errors: bool = True,
    batch_size: int = 25,  # Checkpoint every N samples
    resume: bool = True     # Resume from existing checkpoint
):
    """
    Run SFT dataset collection with batch checkpointing.
    
    Args:
        num_samples: Number of samples to process
        output_dir: Directory to save dataset
        start_idx: Starting index in VQA-RAD
        skip_errors: Continue on errors
        batch_size: Save checkpoint every N samples (default: 25)
        resume: If True, skip samples already in checkpoint file
    """
    print("=" * 80)
    print("🚀 MedXAI SFT Dataset Collection")
    print("=" * 80)
    print(f"Samples to process: {num_samples}")
    print(f"Output directory: {output_dir}")
    print(f"Start index: {start_idx}")
    print(f"Batch size (checkpoint every): {batch_size}")
    print(f"Resume mode: {resume}")
    print()
    
    # Check API key
    if not DEEPINFRA_KEY:
        print("❌ Error: DEEPINFRA_KEY not set")
        return
    
    # Load VQA-RAD
    print("Loading VQA-RAD dataset...")
    dataset = load_dataset("flaviagiammarino/vqa-rad", split="test")
    
    # Filter yes/no questions
    yes_no_samples = [s for s in dataset if s.get('answer', '').lower().strip() in ['yes', 'no']]
    print(f"✓ Found {len(yes_no_samples)} yes/no samples")
    
    # Initialize collector
    collector = SFTDatasetCollector(output_dir=output_dir)
    
    # Resume from checkpoint if exists
    processed_ids = set()
    checkpoint_file = Path(output_dir) / "sft_dataset_checkpoint.json"
    if resume and checkpoint_file.exists():
        print(f"📂 Resuming from checkpoint: {checkpoint_file}")
        collector.load("sft_dataset_checkpoint.json")
        processed_ids = {s["id"] for s in collector.samples}
        print(f"   Already processed: {len(processed_ids)} samples")
    
    # Initialize orchestrator (for P0 and answer, plus running pipeline)
    orchestrator = MedXAIOrchestrator()
    
    # Process samples
    processed = 0
    skipped = 0
    errors = 0
    
    for i in range(start_idx, min(start_idx + num_samples, len(yes_no_samples))):
        sample = yes_no_samples[i]
        sample_id = f"vqa_rad_{i:04d}"
        
        # Skip if already processed (resume mode)
        if sample_id in processed_ids:
            print(f"⏭️ Skipping {sample_id} (already processed)")
            skipped += 1
            continue
        
        print(f"\n{'='*60}")
        print(f"Sample {i+1}/{start_idx + num_samples}: {sample_id}")
        print(f"{'='*60}")
        print(f"Question: {sample['question']}")
        print(f"Expected: {sample.get('answer', 'N/A')}")
        
        # Save image temporarily
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            sample['image'].save(f.name)
            image_path = f.name
        
        start_time = time.time()
        
        try:
            # Run the main pipeline
            input_data = MedXAIInput(image_url=image_path, question=sample['question'])
            result = orchestrator.run(input_data)
            
            # Extract components
            P0 = result.P0
            answer = result.final_answer
            
            # Get all proposed concepts (from new MedXAIOutput field)
            proposed_concepts = result.proposed_concepts if hasattr(result, 'proposed_concepts') else []
            
            # Fallback: If no proposed_concepts, use grounded_concepts as proposed
            if not proposed_concepts:
                proposed_concepts = [
                    {"concept": c.concept, "box": c.box, "box_normalized": getattr(c, 'box_normalized', None)}
                    for c in result.grounded_concepts
                ] if hasattr(result, 'grounded_concepts') and result.grounded_concepts else []
            
            # Split into verified and rejected
            verified_concepts = []
            rejected_concepts = []
            
            for c in result.grounded_concepts:
                c_dict = {
                    "concept": c.concept,
                    "box": c.box,
                    "box_normalized": getattr(c, 'box_normalized', None),
                    "ECUT": c.ECUT,
                    "GCFS": c.GCFS
                }
                
                # Check if passed GCFS
                gcfs = c.GCFS or {}
                if gcfs.get("failure_type") == "PASS":
                    verified_concepts.append(c_dict)
                else:
                    rejected_concepts.append(c_dict)
            
            # Also add verified_concepts from result
            for c in result.verified_concepts:
                c_dict = {
                    "concept": c.concept,
                    "box": c.box,
                    "box_normalized": getattr(c, 'box_normalized', None),
                    "ECUT": c.ECUT,
                    "GCFS": c.GCFS
                }
                
                # Avoid duplicates
                if not any(v["concept"] == c_dict["concept"] for v in verified_concepts):
                    verified_concepts.append(c_dict)
            
            print(f"\nProposed: {len(proposed_concepts)}, Verified: {len(verified_concepts)}, Rejected: {len(rejected_concepts)}")
            
            # Generate Critic feedback
            print("Generating Critic feedback...")
            critic_feedback = critic_generate_feedback(
                image_url=image_path,
                question=sample['question'],
                answer=answer,
                P0=P0,
                proposed_concepts=proposed_concepts,
                verified_concepts=verified_concepts,
                rejected_concepts=rejected_concepts
            )
            
            # Format and add sample
            sft_sample = collector.format_sample(
                sample_id=sample_id,
                image_path=image_path,
                question=sample['question'],
                vlm_answer=answer,
                vlm_confidence=P0,
                proposed_concepts=proposed_concepts,
                verified_concepts=verified_concepts,
                rejected_concepts=rejected_concepts,
                critic_feedback=critic_feedback
            )
            
            collector.add_sample(sft_sample)
            processed += 1
            
            elapsed = time.time() - start_time
            print(f"✓ Sample collected in {elapsed:.1f}s")
            
            # Show snippet of CoT
            cot = critic_feedback.get("grounded_cot", "")
            if cot:
                print(f"\n📝 Grounded CoT (preview):")
                print(cot[:300] + "..." if len(cot) > 300 else cot)
            
        except Exception as e:
            errors += 1
            logger.error(f"Error processing sample {sample_id}: {e}")
            import traceback
            traceback.print_exc()
            
            if not skip_errors:
                raise
        
        finally:
            # Cleanup temp file
            try:
                os.unlink(image_path)
            except:
                pass
        
        # Save checkpoint periodically (every batch_size samples)
        if processed % batch_size == 0 and processed > 0:
            print(f"\n💾 Saving checkpoint at {processed} samples...")
            collector.save("sft_dataset_checkpoint.json")  # Consistent filename for resume
    
    # Final save
    output_file = collector.save("sft_dataset_final.json")
    
    # Summary
    print("\n" + "=" * 80)
    print("📊 COLLECTION COMPLETE")
    print("=" * 80)
    print(f"Processed: {processed}")
    print(f"Skipped (resumed): {skipped}")
    print(f"Errors: {errors}")
    print(f"Dataset saved to: {output_file}")
    
    stats = collector.get_stats()
    print(f"\nDataset Stats:")
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Total verified concepts: {stats['total_verified_concepts']}")
    print(f"  Total rejected concepts: {stats['total_rejected_concepts']}")
    print(f"  Avg verified per sample: {stats['avg_verified_per_sample']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect SFT training dataset")
    parser.add_argument("-n", "--num-samples", type=int, default=10, help="Number of samples")
    parser.add_argument("-o", "--output-dir", type=str, default="./sft_dataset", help="Output directory")
    parser.add_argument("-s", "--start-idx", type=int, default=0, help="Start index")
    parser.add_argument("--skip-errors", action="store_true", default=True, help="Skip errors")
    
    args = parser.parse_args()
    
    run_sft_collection(
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        start_idx=args.start_idx,
        skip_errors=args.skip_errors
    )
