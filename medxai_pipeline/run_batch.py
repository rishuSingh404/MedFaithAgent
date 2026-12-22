"""
MedXAI Batch Runner

Runs the MedXAI pipeline on a batch of samples from the VQA-RAD dataset.
Configurable via command-line arguments and environment variables.
"""

import os
import json
import argparse
import random
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset
from PIL import Image
import torch

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from medxai.orchestrator import MedXAIOrchestrator
from medxai.schemas import MedXAIOutput

def main():
    parser = argparse.ArgumentParser(description="MedXAI Batch Runner")
    parser.add_argument("--samples", type=int, default=10, help="Number of samples to process")
    parser.add_argument("--output", type=str, default="medxai_results.json", help="Output JSON file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for selection")
    parser.add_argument("--start_idx", type=int, default=0, help="Starting index in dataset")
    args = parser.parse_args()

    print(f"🚀 MedXAI Batch Runner starting...")
    print(f"   Samples: {args.samples}")
    print(f"   Output: {args.output}")
    print(f"   Seed: {args.seed}")
    
    # Set seed
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load dataset
    print("📚 Loading VQA-RAD dataset...")
    try:
        dataset = load_dataset("flaviagiammarino/vqa-rad", split="test")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # Select samples
    total_samples = len(dataset)
    indices = list(range(total_samples))
    
    # Simple selection logic: Sequential from start_idx or Random if shuffling desirable
    # User asked for "run as many samples as I want", usually implies sequential or random subset.
    # Let's do random shuffle to get diverse set if start_idx is 0, else sequential.
    if args.start_idx == 0:
        random.shuffle(indices)
        selected_indices = indices[:args.samples]
    else:
        # Sequential slices
        end_idx = min(args.start_idx + args.samples, total_samples)
        selected_indices = indices[args.start_idx : end_idx]
    
    print(f"   selected {len(selected_indices)} samples (Dataset size: {total_samples})")

    # Initialize Orchestrator
    orchestrator = MedXAIOrchestrator()
    
    results = []
    
    # Processing Loop
    for i, idx in enumerate(tqdm(selected_indices)):
        sample = dataset[idx]
        image = sample["image"]
        question = sample["question"]
        answer = sample["answer"]
        
        # Save temporary image for pipeline (Orchestrator expects paths/URLs)
        temp_img_path = f"/tmp/medxai_batch_{idx}.jpg"
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(temp_img_path)
        
        print(f"\n[{i+1}/{args.samples}] Processing ID {idx}: '{question}' (Ans: {answer})")
        
        try:
            # Run Pipeline
            output: MedXAIOutput = orchestrator.process(
                image_url=temp_img_path,
                question=question,
                ground_truth=answer
            )
            
            # Record result
            res_dict = {
                "id": idx,
                "question": question,
                "ground_truth": answer,
                "pipeline_output": output.model_dump()
            }
            results.append(res_dict)
            
            # Save incrementally
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2)
                
        except Exception as e:
            print(f"❌ Error processing sample {idx}: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if os.path.exists(temp_img_path):
                os.remove(temp_img_path)

    print(f"\n✅ Batch complete. Results saved to {args.output}")

if __name__ == "__main__":
    main()
