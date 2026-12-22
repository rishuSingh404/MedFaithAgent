"""
07_build_table.py — Final Table 1 Generator

Reads all eval_results/eval_{tag}.json files and prints the final
Nature-paper-ready Table 1 with mean ± std for all 4 metrics.

Usage:
  python 07_build_table.py
  python 07_build_table.py --eval-dir eval_results/ --output eval_results/table1_final.json
"""

import os, json, argparse
from pathlib import Path

# ─── Expected method order for Table 1 ───────────────────────────────────────
METHOD_ORDER = [
    ("baseline_vanilla",  "Vanilla"),
    ("baseline_cot",      "CoT"),
    ("baseline_react",    "ReAct"),
    ("baseline_vat",      "VAT"),
    ("baseline_tot",      "ToT"),
    ("baseline_faithact", "FaithAct"),
    ("ours_sft",          "SFT (Ours)"),
    ("ours_grpo",         "GRPO (Ours) ★"),
]

METRICS = [
    ("SR",    "SR ↑",   True),     # (key, label, higher_is_better)
    ("Suff",  "Suff ↑", True),
    ("Nec",   "Nec ↑",  True),
    ("Faith", "Faith ↑",True),
]


def load_eval(eval_dir: str, tag: str) -> dict | None:
    path = Path(eval_dir) / f"eval_{tag}.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    return data.get("summary", data)


def format_cell(mean: float, std: float, is_best: bool) -> str:
    cell = f"{mean:.3f}±{std:.3f}"
    if is_best:
        cell = f"**{cell}**"
    return cell


def build_table(eval_dir: str, output_path: str):
    print(f"\nLoading eval results from: {eval_dir}/")

    rows = {}
    for tag, label in METHOD_ORDER:
        data = load_eval(eval_dir, tag)
        if data is None:
            print(f"  [MISSING] eval_{tag}.json — skipping")
            continue
        rows[tag] = {"label": label, "data": data}
        n = data.get("n", "?")
        print(f"  [OK] {label:20s} (n={n})")

    if not rows:
        print("No eval files found. Run 06_eval_all.py first.")
        return

    # Find best per metric (among all methods)
    best = {}
    for mkey, _, hib in METRICS:
        vals = []
        for tag, _ in METHOD_ORDER:
            if tag in rows:
                m = rows[tag]["data"].get(mkey, {})
                vals.append(m.get("mean", 0.0))
            else:
                vals.append(None)

        best_val = None
        for v in vals:
            if v is not None:
                if best_val is None:
                    best_val = v
                elif hib and v > best_val:
                    best_val = v
                elif not hib and v < best_val:
                    best_val = v
        best[mkey] = best_val

    # ─── Print Table ──────────────────────────────────────────────────────────
    COL_W = 18
    metric_labels = [lbl for _, lbl, _ in METRICS]

    print("\n" + "=" * 90)
    print("TABLE 1: Evaluation on VQA-RAD Test Set")
    print("=" * 90)

    # Header
    header = f"{'Method':<22}" + "".join(f"{lbl:>{COL_W}}" for lbl in metric_labels)
    print(header)
    print("-" * 90)

    # Data rows
    table_data = {}
    for tag, label in METHOD_ORDER:
        if tag not in rows:
            continue
        d = rows[tag]["data"]
        row_str = f"{label:<22}"
        row_vals = {}
        for mkey, mlabel, hib in METRICS:
            m_data = d.get(mkey, {})
            mean = m_data.get("mean", 0.0)
            std  = m_data.get("std",  0.0)
            is_best = (best.get(mkey) is not None and abs(mean - best[mkey]) < 1e-6)
            cell = f"{mean:.3f}±{std:.3f}"
            marker = " *" if is_best else "  "
            row_str += f"{cell + marker:>{COL_W}}"
            row_vals[mkey] = {"mean": mean, "std": std}
        print(row_str)
        table_data[tag] = {"label": label, "metrics": row_vals}

    print("-" * 90)
    print("* = best in column")
    print()
    print("Metrics:")
    print("  SR    = Semantic Recall (|pred ∩ GT concepts| / |GT|)")
    print("  Suff  = Sufficiency (can stated findings alone support the answer?)")
    print("  Nec   = Necessity / CN (does removing a cited finding change the answer?)")
    print("  Faith = Faithfulness (are visual claims in reasoning grounded in image?)")
    print()
    print("Notes:")
    print("  Suff / Nec for all methods computed via LLM-as-judge (text-only approximation).")
    print("  Baselines use Qwen3-VL-235B (API); SFT/GRPO use fine-tuned Qwen2.5-VL-7B.")
    print("  ★ GRPO trained with faithfulness reward R2 and causal attribution reward R3.")
    print("=" * 90)

    # ─── LaTeX Table ──────────────────────────────────────────────────────────
    print("\n% --- LaTeX Table (copy into paper) ---")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Evaluation on VQA-RAD Test Set ($N=451$). "
          r"$\uparrow$ higher is better. "
          r"$\dagger$Suff/Nec computed via LLM-as-judge text approximation. "
          r"$\star$GRPO trained with faithfulness ($R_2$) and causal attribution ($R_3$) rewards.}")
    print(r"\label{tab:main}")
    print(r"\small")
    print(r"\begin{tabular}{lcccc}")
    print(r"\toprule")
    print(r"Method & SR$\uparrow$ & Suff$\uparrow$ & Nec$\uparrow$ & Faith$\uparrow$ \\")
    print(r"\midrule")

    for tag, label in METHOD_ORDER:
        if tag not in table_data:
            continue
        vals = table_data[tag]["metrics"]
        cells = []
        for mkey, _, hib in METRICS:
            m = vals.get(mkey, {"mean": 0.0, "std": 0.0})
            mean, std = m["mean"], m["std"]
            is_best = (best.get(mkey) is not None and abs(mean - best[mkey]) < 1e-6)
            cell = f"{mean:.3f}$\\pm${std:.3f}"
            if is_best:
                cell = f"\\textbf{{{cell}}}"
            cells.append(cell)

        # Separator before our methods
        if tag == "ours_sft":
            print(r"\midrule")

        latex_label = label.replace("★", r"$\star$").replace("↑","")
        print(f"{latex_label} & " + " & ".join(cells) + r" \\")

    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")
    print("% --- End LaTeX Table ---")

    # ─── Save JSON ────────────────────────────────────────────────────────────
    final = {
        "table": table_data,
        "best_per_metric": {k: v for k, v in best.items()},
        "notes": {
            "baseline_model": "Qwen/Qwen3-VL-235B-A22B-Instruct",
            "our_model_base": "Qwen2.5-VL-7B-Instruct (fine-tuned)",
            "sr_judge":    "meta-llama/Llama-3.3-70B-Instruct",
            "faith_judge": "meta-llama/Llama-3.2-90B-Vision-Instruct",
            "suff_nec": "LLM-as-judge (text-only approximation)",
        }
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(final, f, indent=2)
    print(f"\nFull table saved → {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Build final Table 1 from eval results")
    parser.add_argument("--eval-dir",  default="eval_results")
    parser.add_argument("--output",    default="eval_results/table1_final.json")
    args = parser.parse_args()

    build_table(args.eval_dir, args.output)


if __name__ == "__main__":
    main()
