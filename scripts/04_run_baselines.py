"""
04_run_baselines.py — Baseline Inference via DeepInfra API

Runs 5 prompting paradigms on the VQA-RAD test set:
  - Vanilla  : Direct IO prompting
  - CoT      : Chain-of-Thought (step-by-step)
  - ReAct    : Thought → Action → Observation loop
  - VAT      : Visual Abstract Thinking (2-stage)
  - ToT      : Tree of Thoughts (3 branches + vote)

Model: Qwen/Qwen2-VL-72B-Instruct (via DeepInfra API)
API Key: DEEPINFRA_API_KEY or DEEPINFRA_KEY env variable

Output: results/baseline_{method}.json
"""

import os, sys, json, base64, io, time, argparse, re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset
from openai import OpenAI
from PIL import Image

# ─── API Setup ───────────────────────────────────────────────────────────────
DEEPINFRA_KEY = os.environ.get("DEEPINFRA_API_KEY") or os.environ.get("DEEPINFRA_KEY") or ""
if not DEEPINFRA_KEY:
    print("ERROR: Set DEEPINFRA_API_KEY or DEEPINFRA_KEY env variable.")
    sys.exit(1)

client = OpenAI(
    api_key=DEEPINFRA_KEY,
    base_url="https://api.deepinfra.com/v1/openai"
)

BASE_MODEL  = "Qwen/Qwen3-VL-235B-A22B-Instruct"
VOTE_MODEL  = "meta-llama/Llama-3.3-70B-Instruct"   # text-only for ToT vote
MAX_TOKENS  = 600
TIMEOUT_S   = 90

# ─── Prompts ─────────────────────────────────────────────────────────────────

VANILLA_PROMPT = """You are a medical AI assistant. Look at this radiology image carefully.

Question: {question}

Provide a concise, direct answer based on what you observe.
Answer:"""

COT_PROMPT = """You are a senior radiologist. Examine this medical image carefully.

Question: {question}

Let's reason step by step:
Step 1 — Visual Observations: What are the key findings in this image?
Step 2 — Relevance: Which observations are relevant to answering the question?
Step 3 — Conclusion: Based on the evidence, what is the answer?

Final Answer:"""

REACT_PROMPT = """Solve this medical VQA task using Reasoning and Acting (ReAct).

Question: {question}

Use the format below. "Action: Inspect" means examining a region of the image.

Thought 1: I need to identify what is relevant for this question.
Action 1: Inspect [overall image structure and modality]
Observation 1: [Describe the main anatomical structures visible]

Thought 2: I need to examine the relevant area more closely.
Action 2: Inspect [the area most relevant to the question]
Observation 2: [Describe specific findings in that area]

Thought 3: Based on my observations, I can now answer.
Action 3: Conclude
Observation 3: [Final reasoning and answer]

Final Answer:"""

VAT_ABSTRACT_PROMPT = """You are a radiologist. Analyze this medical image and produce a structured Visual Abstract.

Question context: {question}

A Visual Abstract captures only the ESSENTIAL visual elements needed to answer the question,
eliminating redundant detail.

Visual Abstract:
- Image modality: [X-Ray / CT / MRI / Ultrasound / etc.]
- Key anatomical structures visible: [List with brief status e.g. "Heart: normal size"]
- Relevant pathological findings: [List only clinically significant observations, or "None"]
- Spatial relationships relevant to question: [Only if needed]

Be concise. Focus on what matters for answering: {question}"""

VAT_ANSWER_PROMPT = """Using the Visual Abstract below, answer the medical question.

Question: {question}

Visual Abstract:
{abstract}

Based ONLY on the information in the Visual Abstract above (do not hallucinate beyond it):
Reasoning: [1-2 sentences connecting abstract findings to the question]
Answer:"""

TOT_BRANCH_PROMPT = """You are a radiologist examining a medical image. Answer this question with careful reasoning.

Question: {question}

Examine the image thoroughly and provide:
1. What you observe that is relevant
2. Your clinical interpretation
3. Your final answer

Response:"""

TOT_VOTE_PROMPT = """You are a senior medical AI evaluator.

For the question: "{question}"
Ground truth context: the question is from a radiology VQA dataset.

Here are 3 different medical AI responses:

--- Response 1 ---
{r1}

--- Response 2 ---
{r2}

--- Response 3 ---
{r3}

Which response is most clinically accurate and well-reasoned?
Analyze briefly, then provide the final answer extracted from the best response.

Return ONLY valid JSON (no markdown):
{{"best_response": 1, "final_answer": "...", "reasoning": "one sentence"}}"""

FAITHACT_PROMPT = """You are a medical AI assistant using the FaithAct framework (Faithful-First Reasoning, Planning, and Acting).
Examine this medical image carefully.

Question: {question}

Follow the FaithAct methodology strictly:
1. Faithful Visual Grounding: List exactly what is visible in the image without making clinical assumptions yet.
2. Claim Verification: Verify if these visual facts are sufficient to answer the question.
3. Logical Reasoning: Connect the verified visual facts to clinical knowledge.
4. Final Answer: Provide the final answer based ONLY on the verified visual facts.

Final Answer:"""


# ─── API Helpers ─────────────────────────────────────────────────────────────

def encode_pil(pil_img: Image.Image) -> str:
    """Encode PIL image to base64 JPEG."""
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def call_vlm(prompt: str, img_b64: str, temperature: float = 0.0,
             max_tokens: int = MAX_TOKENS, retries: int = 3) -> str:
    """Call vision LLM with image."""
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=BASE_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{img_b64}"
                        }}
                    ]
                }],
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=TIMEOUT_S,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt == retries - 1:
                return f"[API_ERROR: {e}]"
            time.sleep(2 ** attempt)
    return "[API_ERROR: max retries]"


def call_text(prompt: str, retries: int = 3) -> str:
    """Call text-only LLM (for ToT vote)."""
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=VOTE_MODEL,
                messages=[
                    {"role": "system", "content": "You output only valid raw JSON, no markdown."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=200,
                temperature=0.0,
                timeout=60,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt == retries - 1:
                return "{}"
            time.sleep(2 ** attempt)
    return "{}"


# ─── Method Implementations ───────────────────────────────────────────────────

def run_vanilla(question: str, img_b64: str) -> dict:
    prompt = VANILLA_PROMPT.format(question=question)
    output = call_vlm(prompt, img_b64)
    return {"pred_output": output, "reasoning": ""}


def run_cot(question: str, img_b64: str) -> dict:
    prompt = COT_PROMPT.format(question=question)
    output = call_vlm(prompt, img_b64)
    # Split reasoning from final answer
    if "Final Answer:" in output:
        parts = output.split("Final Answer:", 1)
        reasoning = parts[0].strip()
        answer = parts[1].strip()
    else:
        reasoning = output
        answer = output.split("\n")[-1].strip()
    return {"pred_output": output, "reasoning": reasoning, "answer": answer}


def run_react(question: str, img_b64: str) -> dict:
    prompt = REACT_PROMPT.format(question=question)
    output = call_vlm(prompt, img_b64)
    if "Final Answer:" in output:
        answer = output.split("Final Answer:", 1)[1].strip().split("\n")[0]
    else:
        answer = output.split("\n")[-1].strip()
    return {"pred_output": output, "reasoning": output, "answer": answer}


def run_vat(question: str, img_b64: str) -> dict:
    # Stage 1: Generate visual abstract
    p1 = VAT_ABSTRACT_PROMPT.format(question=question)
    abstract = call_vlm(p1, img_b64, temperature=0.0)

    # Stage 2: Answer from abstract (vision model still sees image for grounding)
    p2 = VAT_ANSWER_PROMPT.format(question=question, abstract=abstract)
    output = call_vlm(p2, img_b64, temperature=0.0)

    if "Answer:" in output:
        answer = output.split("Answer:", 1)[1].strip().split("\n")[0]
    else:
        answer = output.split("\n")[-1].strip()

    return {
        "pred_output": output,
        "abstract": abstract,
        "reasoning": output,
        "answer": answer
    }


def run_tot(question: str, img_b64: str) -> dict:
    # Generate 3 independent branches at T=0.7
    prompt = TOT_BRANCH_PROMPT.format(question=question)
    branches = []
    for _ in range(3):
        branch = call_vlm(prompt, img_b64, temperature=0.7, max_tokens=400)
        branches.append(branch)

    # Vote (text-only judge)
    vote_prompt = TOT_VOTE_PROMPT.format(
        question=question,
        r1=branches[0][:600],
        r2=branches[1][:600],
        r3=branches[2][:600]
    )
    vote_raw = call_text(vote_prompt)

    # Parse vote
    try:
        vote_raw_clean = vote_raw.replace("```json", "").replace("```", "").strip()
        vote_data = json.loads(vote_raw_clean)
        final_answer = vote_data.get("final_answer", "")
        best_idx = vote_data.get("best_response", 1) - 1
        best_branch = branches[min(best_idx, 2)]
    except Exception:
        # Fallback: use first branch
        final_answer = branches[0].split("\n")[-1].strip()
        best_branch = branches[0]

    combined = "\n\n---\n".join([f"Branch {i+1}:\n{b}" for i, b in enumerate(branches)])
    return {
        "pred_output": best_branch,
        "branches": branches,
        "vote_raw": vote_raw,
        "reasoning": combined,
        "answer": final_answer
    }


def run_faithact(question: str, img_b64: str) -> dict:
    prompt = FAITHACT_PROMPT.format(question=question)
    output = call_vlm(prompt, img_b64)
    if "Final Answer:" in output:
        parts = output.split("Final Answer:", 1)
        reasoning = parts[0].strip()
        answer = parts[1].strip()
    else:
        reasoning = output
        answer = output.split("\n")[-1].strip()
    return {"pred_output": output, "reasoning": reasoning, "answer": answer}


METHOD_FNS = {
    "vanilla":  run_vanilla,
    "cot":      run_cot,
    "react":    run_react,
    "vat":      run_vat,
    "tot":      run_tot,
    "faithact": run_faithact,
}


# ─── Per-Sample Processing ────────────────────────────────────────────────────

def process_sample(item: dict, q2img: dict, method: str) -> dict | None:
    question = item.get("question", item.get("question_full", "")).strip()
    gt_answer = str(item.get("answer", item.get("gt_answer", ""))).strip()
    source_id = item.get("source_id", item.get("idx", item.get("id", -1)))

    # Match image by question (case-insensitive)
    img_b64 = q2img.get(question.lower())
    if not img_b64:
        # Try with minor normalisation
        for k in q2img:
            if question.lower()[:60] in k or k[:60] in question.lower():
                img_b64 = q2img[k]
                break

    if not img_b64:
        return {"source_id": source_id, "question": question, "gt_answer": gt_answer,
                "pred_output": "[NO_IMAGE]", "method": method, "error": "image_not_found"}

    try:
        result = METHOD_FNS[method](question, img_b64)
    except Exception as e:
        result = {"pred_output": f"[ERROR: {e}]", "reasoning": ""}

    return {
        "source_id": source_id,
        "question": question,
        "gt_answer": gt_answer,
        "method": method,
        **result
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run baseline methods via DeepInfra API")
    parser.add_argument("--methods", nargs="+",
                        default=["vanilla", "cot", "react", "vat", "tot", "faithact"],
                        choices=list(METHOD_FNS.keys()))
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--workers", type=int, default=12,
                        help="Parallel API workers (reduce if rate limited)")
    parser.add_argument("--n", type=int, default=None, help="Limit samples (for testing)")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ── Load test set ──────────────────────────────────────────────────────────
    print("Loading test dataset: rishuKumar404/vqa-rad-sft-v3-test ...")
    test_ds = load_dataset("rishuKumar404/vqa-rad-sft-v3-test", split="train")
    samples = list(test_ds)
    if args.n:
        samples = samples[:args.n]
    print(f"  {len(samples)} test samples loaded.")

    # ── Load images ────────────────────────────────────────────────────────────
    print("Loading images from flaviagiammarino/vqa-rad ...")
    vqa_rad = load_dataset("flaviagiammarino/vqa-rad", split="test")
    q2img: dict[str, str] = {}
    for row in tqdm(vqa_rad, desc="Encoding images"):
        img_b64 = encode_pil(row["image"])
        q2img[row["question"].strip().lower()] = img_b64
    print(f"  {len(q2img)} images encoded.")

    # ── Run each method ────────────────────────────────────────────────────────
    for method in args.methods:
        out_path = Path(args.output_dir) / f"baseline_{method}.json"

        # Resume support
        results, done_ids = [], set()
        if out_path.exists():
            with open(out_path) as f:
                existing = json.load(f)
            # Filter out any results that had an API error
            valid_results = []
            for r in existing.get("results", []):
                pred = str(r.get("pred_output", ""))
                if "error" not in r and "[API_ERROR" not in pred and "[ERROR" not in pred and "[NO_IMAGE]" not in pred:
                    valid_results.append(r)
            results = valid_results
            done_ids = {r["source_id"] for r in results}
            print(f"[{method}] Resuming — {len(done_ids)} successful samples already done.")

        pending = [s for s in samples
                   if s.get("source_id", s.get("idx", -1)) not in done_ids]

        if not pending:
            print(f"[{method}] All samples done. Skipping.")
            continue

        print(f"\n[{method}] Running {len(pending)} samples with {args.workers} workers ...")

        def save_checkpoint():
            with open(out_path, "w") as f:
                json.dump({
                    "method": method,
                    "model": BASE_MODEL,
                    "n": len(results),
                    "results": results
                }, f, indent=2)

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_map = {
                executor.submit(process_sample, s, q2img, method): s
                for s in pending
            }
            for i, future in enumerate(
                tqdm(as_completed(future_map), total=len(future_map), desc=method)
            ):
                res = future.result()
                if res:
                    results.append(res)
                if (i + 1) % 25 == 0:
                    save_checkpoint()
                    print(f"  [checkpoint] {len(results)} total saved.")

        save_checkpoint()
        print(f"[{method}] Done. Saved {len(results)} samples → {out_path}")


if __name__ == "__main__":
    main()
