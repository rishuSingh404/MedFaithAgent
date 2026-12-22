"""
MedXAI SFT Dataset Collection - LOCAL Version

This script runs without the `datasets` package by using pre-downloaded VQA-RAD images.
Upload the `vqa_rad_local/` folder along with `medxai/` to your server.
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from orchestrator import run_medxai_fallback
from tools.qwen_critic import critic_generate_feedback
from tools.dataset_collector import SFTDatasetCollector
from config import DEEPINFRA_KEY

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_local_dataset(data_dir: str):
    """Load VQA-RAD from local directory instead of HuggingFace."""
    metadata_path = os.path.join(data_dir, "metadata.json")
    
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"metadata.json not found in {data_dir}")
    
    with open(metadata_path, 'r') as f:
        samples = json.load(f)
    
    # Add full image paths
    for sample in samples:
        sample['image_path_full'] = os.path.join(data_dir, sample['image_path'])
    
    return samples


def run_sft_collection_local(
    data_dir: str = "./vqa_rad_local",
    num_samples: int = 200,
    start_idx: int = 0,
    output_dir: str = "./sft_output",
    batch_size: int = 25,
    skip_errors: bool = True
):
    """
    Run SFT dataset collection using local VQA-RAD images.
    
    Args:
        data_dir: Directory containing vqa_rad_local (images/ + metadata.json)
        num_samples: Number of samples to process
        start_idx: Starting index
        output_dir: Output directory for SFT dataset
        batch_size: Checkpoint every N samples
        skip_errors: Continue on errors
    """
    print("=" * 70)
    print("🚀 MedXAI SFT Dataset Collection (LOCAL)")
    print("=" * 70)
    print(f"Data directory: {data_dir}")
    print(f"Samples: {num_samples} (starting at {start_idx})")
    print(f"Output: {output_dir}")
    print(f"Batch size: {batch_size}")
    print()
    
    # Check API key
    if not DEEPINFRA_KEY:
        print("❌ Error: DEEPINFRA_KEY not set")
        print("   Set it with: export DEEPINFRA_KEY='your_key_here'")
        return
    
    # Load local dataset
    print("Loading local VQA-RAD dataset...")
    samples = load_local_dataset(data_dir)
    print(f"✓ Found {len(samples)} samples")
    
    # Initialize collector
    collector = SFTDatasetCollector(output_dir=output_dir)
    
    # Process samples
    processed = 0
    errors = 0
    
    end_idx = min(start_idx + num_samples, len(samples))
    
    for i in range(start_idx, end_idx):
        sample = samples[i]
        sample_id = sample['id']
        image_path = sample['image_path_full']
        question = sample['question']
        ground_truth = sample['answer']
        
        print(f"\n{'='*60}")
        print(f"Sample {i+1-start_idx}/{num_samples}: {sample_id}")
        print(f"{'='*60}")
        print(f"Question: {question}")
        print(f"Ground Truth: {ground_truth}")
        
        start_time = time.time()
        
        try:
            # Run pipeline
            result = run_medxai_fallback(
                image_url=image_path,
                question=question
            )
            
            # Extract results
            P0 = result.get('P0', 0.5)
            answer = result.get('final_answer', 'unknown')
            
            # Check if VLM matches ground truth
            vlm_correct = answer.lower().replace('(logit-derived)', '').strip() == ground_truth.lower().strip()
            print(f"  VLM: {answer} (P0={P0:.3f}) {'✓' if vlm_correct else '✗'}")
            
            # Extract concepts
            grounded = result.get('grounded_concepts', [])
            verified_list = result.get('verified_concepts', [])
            proposed_list = result.get('proposed_concepts', grounded)
            
            proposed = [{'concept': c.get('concept', ''), 'box': c.get('box', []), 'box_normalized': c.get('box_normalized')} for c in proposed_list]
            verified = []
            rejected = []
            
            # Separate verified vs rejected
            for c in grounded:
                gcfs = c.get('GCFS', {})
                c_dict = {
                    'concept': c.get('concept', ''),
                    'box': c.get('box', []),
                    'box_normalized': c.get('box_normalized'),
                    'ECUT': c.get('ECUT', {}),
                    'GCFS': gcfs
                }
                if gcfs.get('failure_type') == 'PASS':
                    verified.append(c_dict)
                else:
                    rejected.append(c_dict)
            
            # Add from verified_concepts list
            for c in verified_list:
                c_dict = {
                    'concept': c.get('concept', ''),
                    'box': c.get('box', []),
                    'box_normalized': c.get('box_normalized'),
                    'ECUT': c.get('ECUT', {}),
                    'GCFS': c.get('GCFS', {})
                }
                if not any(v['concept'] == c_dict['concept'] for v in verified):
                    verified.append(c_dict)
            
            print(f"  Proposed: {len(proposed)}, Verified: {len(verified)}, Rejected: {len(rejected)}")
            
            # Get Critic feedback
            print("  Generating Critic feedback...")
            feedback = critic_generate_feedback(
                image_url=image_path,
                question=question,
                answer=answer,
                P0=P0,
                proposed_concepts=proposed,
                verified_concepts=verified,
                rejected_concepts=rejected
            )
            
            # Format and save
            sft_sample = collector.format_sample(
                sample_id=sample_id,
                image_path=image_path,
                question=question,
                vlm_answer=answer,
                vlm_confidence=P0,
                proposed_concepts=proposed,
                verified_concepts=verified,
                rejected_concepts=rejected,
                critic_feedback=feedback
            )
            
            # Add ground truth and VLM accuracy
            sft_sample['ground_truth'] = ground_truth
            sft_sample['vlm_correct'] = vlm_correct
            
            collector.add_sample(sft_sample)
            processed += 1
            
            elapsed = time.time() - start_time
            print(f"  ✓ Done in {elapsed:.1f}s")
            
        except Exception as e:
            errors += 1
            logger.error(f"Error processing sample {sample_id}: {e}")
            import traceback
            traceback.print_exc()
            
            if not skip_errors:
                raise
        
        # Checkpoint periodically
        if processed % batch_size == 0 and processed > 0:
            print(f"\n💾 Saving checkpoint ({processed} samples)...")
            collector.save("checkpoint.json")
    
    # Final save
    output_file = collector.save("sft_dataset.json")
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 COLLECTION COMPLETE")
    print("=" * 70)
    print(f"Processed: {processed}")
    print(f"Errors: {errors}")
    print(f"Dataset saved to: {output_file}")
    
    stats = collector.get_stats()
    print(f"\nDataset Stats:")
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Total verified concepts: {stats['total_verified_concepts']}")
    print(f"  Avg verified per sample: {stats['avg_verified_per_sample']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SFT Dataset Collection (LOCAL)")
    parser.add_argument("-d", "--data-dir", type=str, default="./vqa_rad_local", 
                        help="Directory with local VQA-RAD data")
    parser.add_argument("-n", "--num-samples", type=int, default=200, 
                        help="Number of samples")
    parser.add_argument("-s", "--start-idx", type=int, default=0, 
                        help="Start index")
    parser.add_argument("-o", "--output-dir", type=str, default="./sft_output", 
                        help="Output directory")
    parser.add_argument("-b", "--batch-size", type=int, default=25, 
                        help="Checkpoint batch size")
    parser.add_argument("--skip-errors", action="store_true", default=True, 
                        help="Skip errors")
    
    args = parser.parse_args()
    
    run_sft_collection_local(
        data_dir=args.data_dir,
        num_samples=args.num_samples,
        start_idx=args.start_idx,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        skip_errors=args.skip_errors
    )
