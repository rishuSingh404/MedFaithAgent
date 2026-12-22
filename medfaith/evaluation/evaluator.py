"""
evaluator.py — Unified Benchmark Evaluation Runner
===================================================
Evaluates model predictions across the 4 key explainability dimensions:
    - Answer Accuracy (Acc)
    - Semantic Matching (SM)
    - Visual Sufficiency (Suff)
    - Causal Necessity (Nec)
    - Explanation Faithfulness (Faith)
"""

import os
import json
from typing import Dict, Any, List, Optional
import numpy as np
from tqdm import tqdm
from .metrics import (
    compute_accuracy,
    evaluate_semantic_matching,
    evaluate_sufficiency,
    evaluate_necessity,
    evaluate_faithfulness
)
from .judge import MultimodalJudgeClient


class BenchmarkEvaluator:
    """Evaluates test splits and computes benchmark metrics."""

    def __init__(
        self,
        judge_client: Optional[MultimodalJudgeClient] = None,
        vision_judge_client: Optional[MultimodalJudgeClient] = None,
        output_dir: str = "eval_results"
    ):
        self.judge = judge_client or MultimodalJudgeClient()
        self.vision_judge = vision_judge_client or self.judge
        self.output_dir = output_dir

    def evaluate_sample(self, item: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, float]:
        """Evaluates a single prediction against ground-truth item."""
        image = item["image"]
        question = item["question"]
        gt_answer = item["answer"]
        gt_concepts = item.get("concepts", [])

        pred_answer = prediction.get("answer", "")
        reasoning = prediction.get("chain_of_thought", prediction.get("raw_completion", ""))
        full_output = prediction.get("raw_completion", f"Concepts: {prediction.get('concepts')}\nChain-of-Thought: {reasoning}")

        # 1. Accuracy
        acc = compute_accuracy(pred_answer, gt_answer)

        # 2. Semantic Matching
        sm_res = evaluate_semantic_matching(self.judge, gt_concepts, full_output)
        sm = sm_res["sm_score"]

        # 3. Sufficiency
        suff_res = evaluate_sufficiency(self.judge, image, question, pred_answer, reasoning)
        suff = suff_res["sufficiency_score"]

        # 4. Necessity
        nec_res = evaluate_necessity(self.judge, image, question, pred_answer, reasoning)
        nec = nec_res["necessity_score"]

        # 5. Faithfulness
        faith_res = evaluate_faithfulness(self.vision_judge, image, question, reasoning)
        faith = faith_res["faithfulness_score"]

        return {
            "acc": float(acc),
            "sm": float(sm),
            "suff": float(suff),
            "nec": float(nec),
            "faith": float(faith)
        }

    def evaluate_dataset(
        self,
        dataset,
        predict_fn,
        tag: str = "medfaith_ours",
        max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        """Runs evaluation over the full test dataset and aggregates results."""
        os.makedirs(self.output_dir, exist_ok=True)
        results = []

        n = len(dataset) if max_samples is None else min(len(dataset), max_samples)
        pbar = tqdm(range(n), desc=f"Evaluating {tag}")

        for idx in pbar:
            item = dataset[idx]
            pred = predict_fn(item["image"], item["question"])
            scores = self.evaluate_sample(item, pred)

            record = {
                "index": idx,
                "question": item["question"],
                "gt_answer": item["answer"],
                "prediction": pred,
                "scores": scores
            }
            results.append(record)

            # Update running averages
            cur_acc = np.mean([r["scores"]["acc"] for r in results])
            cur_faith = np.mean([r["scores"]["faith"] for r in results])
            pbar.set_postfix({"Acc": f"{cur_acc:.3f}", "Faith": f"{cur_faith:.3f}"})

        # Macro averages
        summary = {
            "tag": tag,
            "total_samples": len(results),
            "acc_mean": float(np.mean([r["scores"]["acc"] for r in results])),
            "sm_mean": float(np.mean([r["scores"]["sm"] for r in results])),
            "suff_mean": float(np.mean([r["scores"]["suff"] for r in results])),
            "nec_mean": float(np.mean([r["scores"]["nec"] for r in results])),
            "faith_mean": float(np.mean([r["scores"]["faith"] for r in results])),
            "detailed_results": results
        }

        out_path = os.path.join(self.output_dir, f"eval_{tag}.json")
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\nSaved evaluation results to {out_path}")
        print(f"Results for {tag}:")
        print(f"  Acc   : {summary['acc_mean']:.3f}")
        print(f"  SM    : {summary['sm_mean']:.3f}")
        print(f"  Suff  : {summary['suff_mean']:.3f}")
        print(f"  Nec   : {summary['nec_mean']:.3f}")
        print(f"  Faith : {summary['faith_mean']:.3f}")

        return summary
