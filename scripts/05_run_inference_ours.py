"""
05_run_inference_ours.py — SFT / GRPO Local Inference (ragpu004)

Loads a fine-tuned checkpoint (SFT or GRPO) via Unsloth and runs inference
over the full VQA-RAD test set.

Usage:
  python 05_run_inference_ours.py --model checkpoints/sft_v1/final --tag sft
  python 05_run_inference_ours.py --model checkpoints/grpo_v2/final --tag grpo

Output: results/ours_{tag}.json
"""

import os, sys, json, re, argparse, io, base64
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset
from PIL import Image

# ─── Prompt Template (matches SFT/GRPO training format) ───────────────────────

RADLEX_VOCAB = (
    "opacity, consolidation, effusion, cardiomegaly, infiltrate, atelectasis, "
    "pneumothorax, mass, nodule, fracture, edema, emphysema, pleural, mediastinum, "
    "trachea, carina, hilum, costophrenic, diaphragm, aorta, cardiac, pulmonary, "
    "airspace, interstitial, vascular, lucency, density, calcification, lymphadenopathy"
)

SYSTEM_PROMPT = (
    "You are an expert radiologist providing structured, evidence-based medical image analysis.\n"
    "Available RadLex Vocabulary (use these terms): " + RADLEX_VOCAB
)

USER_TEMPLATE = """Analyze this radiology image and answer the clinical question.

Question: {question}

Provide a structured response in EXACTLY this format:

<concepts>
[ConceptName] [Tag] [x1, y1, x2, y2]
...
(Tag must be one of: [Causal] [Context] [Perception] [Unlocalized])
(Coordinates 0-1000 scale)
</concepts>

<dag>
Concept1 -> Concept2 -> Answer
</dag>

<answer>
Your concise clinical answer here
</answer>"""


def build_messages(question: str, image: Image.Image, tokenizer) -> list:
    """Build conversation messages for Unsloth VisionModel."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": USER_TEMPLATE.format(question=question)},
            ],
        }
    ]


def extract_answer(text: str) -> str:
    """Extract the <answer> tag content."""
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Fallback: last non-empty line
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[-1] if lines else text.strip()[:200]


def run_inference(checkpoint: str, tag: str, output_dir: str,
                  n: int = None, batch_size: int = 1):
    """Main inference loop."""
    from unsloth import FastVisionModel
    import torch

    out_path = Path(output_dir) / f"ours_{tag}.json"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── Resume support ─────────────────────────────────────────────────────────
    results, done_ids = [], set()
    if out_path.exists():
        with open(out_path) as f:
            existing = json.load(f)
        results = existing.get("results", [])
        done_ids = {r["source_id"] for r in results}
        print(f"Resuming: {len(done_ids)} samples already done.")

    # ── Load model ─────────────────────────────────────────────────────────────
    print(f"\nLoading model from: {checkpoint}")
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=checkpoint,
        load_in_4bit=True,
        dtype=None,
    )
    FastVisionModel.for_inference(model)
    print("Model loaded. Starting inference...")

    # ── Load datasets ──────────────────────────────────────────────────────────
    print("Loading test set: rishuKumar404/vqa-rad-sft-v3-test ...")
    test_ds  = load_dataset("rishuKumar404/vqa-rad-sft-v3-test", split="train")
    print("Loading images: flaviagiammarino/vqa-rad ...")
    vqa_rad  = load_dataset("flaviagiammarino/vqa-rad", split="test")

    # Build question → image mapping
    q2img: dict[str, Image.Image] = {}
    for row in tqdm(vqa_rad, desc="Indexing images"):
        q2img[row["question"].strip().lower()] = row["image"].convert("RGB")

    samples = list(test_ds)
    if n:
        samples = samples[:n]

    pending = [s for s in samples
               if s.get("source_id", s.get("idx", -1)) not in done_ids]

    print(f"{len(pending)} samples to process.")

    def save():
        with open(out_path, "w") as f:
            json.dump({
                "model": checkpoint,
                "tag": tag,
                "n": len(results),
                "results": results
            }, f, indent=2)

    for i, item in enumerate(tqdm(pending, desc=f"[{tag}] inference")):
        question  = item.get("question", "").strip()
        gt_answer = str(item.get("answer", item.get("gt_answer", ""))).strip()
        source_id = item.get("source_id", item.get("idx", i))

        image = q2img.get(question.lower())
        if not image:
            # Fuzzy match
            for k, v in q2img.items():
                if question.lower()[:50] in k:
                    image = v
                    break

        if not image:
            results.append({
                "source_id": source_id,
                "question": question,
                "gt_answer": gt_answer,
                "pred_output": "[NO_IMAGE]",
                "answer": "",
                "tag": tag,
                "error": "image_not_found"
            })
            continue

        try:
            messages = build_messages(question, image, tokenizer)
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            inputs = tokenizer(
                [image],
                text=[text],
                return_tensors="pt",
            ).to(model.device)

            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    temperature=1.0,   # ignored when do_sample=False
                    use_cache=True,
                )

            # Decode only the new tokens
            n_input = inputs["input_ids"].shape[1]
            pred_text = tokenizer.decode(
                out_ids[0][n_input:],
                skip_special_tokens=True
            ).strip()

        except Exception as e:
            pred_text = f"[INFERENCE_ERROR: {e}]"

        results.append({
            "source_id": source_id,
            "question": question,
            "gt_answer": gt_answer,
            "pred_output": pred_text,
            "answer": extract_answer(pred_text),
            "tag": tag,
        })

        if (i + 1) % 25 == 0:
            save()
            print(f"  [checkpoint] {len(results)} saved.")

    save()
    print(f"\n[{tag}] Done. {len(results)} samples → {out_path}")

    # Quick accuracy preview
    correct = sum(
        1 for r in results
        if r.get("gt_answer", "").lower().strip() in r.get("answer", "").lower()
        or r.get("answer", "").lower().strip() in r.get("gt_answer", "").lower()
    )
    print(f"[{tag}] Approximate token-overlap accuracy: {correct}/{len(results)} "
          f"= {100*correct/max(1, len(results)):.1f}%")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run SFT/GRPO inference locally via Unsloth")
    parser.add_argument("--model", required=True,
                        help="Path to checkpoint, e.g. checkpoints/grpo_v2/final")
    parser.add_argument("--tag", required=True,
                        help="Label for this run: 'sft' or 'grpo'")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--n", type=int, default=None, help="Limit samples")
    args = parser.parse_args()

    run_inference(
        checkpoint=args.model,
        tag=args.tag,
        output_dir=args.output_dir,
        n=args.n,
    )


if __name__ == "__main__":
    main()
