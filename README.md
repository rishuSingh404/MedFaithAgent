# MedFaithAgent: Causally Faithful Medical VLM Explanations via Verification and Distillation

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/arXiv-Preprint-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/rishuKumar404/MedFaith-Bench"><img src="https://img.shields.io/badge/Dataset-HuggingFace-yellow.svg" alt="Dataset"></a>
  <a href="https://rishusingh404.github.io/MedFaithAgent/"><img src="https://img.shields.io/badge/Project-Page-green.svg" alt="Project Page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License"></a>
</p>

> **MedFaithAgent: Causally Faithful Medical VLM Explanations via Verification and Distillation**
> Akash Ghosh¹ · Rishu Kumar Singh¹ · Jinghui Zhang² · Lang Gao² · Dr Priti Singh¹ · Suvrankar Datta³ · Chirag Agarwal⁴ · Sriparna Saha¹ · Xiuying Chen²
> ¹Indian Institute of Technology Patna &nbsp;|&nbsp; ²Mohamed bin Zayed University of Artificial Intelligence &nbsp;|&nbsp; ³Ashoka University &nbsp;|&nbsp; ⁴University of Virginia, Charlottesville

---

## Abstract

Vision-language models (VLMs) can explain their answers to clinical questions, yet these explanations need not reflect the visual evidence driving their predictions. Prompting methods such as chain-of-thought generate structured reasoning without guaranteeing its faithfulness, while causal attribution methods verify faithfulness only post hoc, at high per-example cost, and without teaching models to generate faithful explanations.

To address this gap, we introduce **MedFaithAgent**, an agentic framework that makes causal faithfulness a trainable property of deployable VLMs. It identifies clinical concepts that are causally necessary, jointly sufficient, and visually grounded, using a counterfactual test calibrated against random equal-area removals and an actor–critic loop that repairs failing concepts. These verified explanations are distilled into a student model via supervised fine-tuning and verification-aligned reinforcement learning, enabling faithful explanations in a single forward pass.

Since most existing medical VQA benchmarks evaluate only answer correctness, we introduce **MedFaith-Bench**, a clinically verified radiology benchmark spanning CT, MRI, and X-ray, annotated with causally verified concepts and grounded reasoning. Averaged over VQA-RAD, SLAKE, and PathVQA, the distilled student outperforms six prompting baselines, improving Faithfulness by **25%** and Causal Necessity by **50%** (relative) over chain-of-thought, and by **9.5%** and **19%** over the strongest baseline, FaithAct. The gains also hold on the held-out PMC-VQA benchmark.

---

## Architecture

![MedFaithAgent Architecture](assets/overview.png)

1. **Concept Proposal & Spatial Grounding** — Actor VLM proposes candidate clinical findings, localized via GroundingDINO + MedSAM + EVA-CLIP.
2. **ECUT Counterfactual Necessity Test** — Removes each grounded region via LaMa inpainting and compares verifier confidence drop against $K=10$ equal-area random removals ($p < 0.1$).
3. **GCFS Verification & Repair** — Multiplicative Grounding ($G=1$), Robustness ($E\ge 0.5$), and Causal Relevance ($C\ge 0.05$) gates with iterative Actor–Critic repair ($\le 3$ rounds) and joint sufficiency check.
4. **Student Distillation (SFT + GRPO)** — Distills verified explanations into compact LoRA VLM students (Qwen2.5-VL-7B, InternVL3-8B, Qwen3-VL-8B, Qwen3.5-9B) for single-pass inference.

---

## MedFaith-Bench Dataset

Hosted on Hugging Face at **[`rishuKumar404/MedFaith-Bench`](https://huggingface.co/datasets/rishuKumar404/MedFaith-Bench)**:

| Statistic | Value |
|---|---|
| Source Benchmark | VQA-RAD (CT, MRI, X-ray) |
| Total Samples | **2,242** (1,791 train / 451 test) |
| Training Partition | 1,075 SFT (60%) / 716 GRPO (40%) |
| Unique Clinical Findings | **162** |
| Total Concept Mentions | **13,062** (mean **5.83** / sample; 6: 84%, 5: 15%, 4: 1%) |
| Question Types | 53.0% Closed (Yes/No) · 47.0% Open-Ended |

```python
from datasets import load_dataset

ds = load_dataset("rishuKumar404/MedFaith-Bench")
print(ds)  # DatasetDict({train: 1791 rows, test: 451 rows})
```

---

## Experimental Results

### Main Results (Macro-Averaged across VQA-RAD, SLAKE, and PathVQA)

| Method | Acc ($\uparrow$) | SM ($\uparrow$) | Suff ($\uparrow$) | Nec ($\uparrow$) | Faith ($\uparrow$) |
|---|---:|---:|---:|---:|---:|
| Zero Shot Prompting | 0.636 | 0.130 | 0.501 | 0.296 | 0.456 |
| CoT (Wei et al.) | 0.666 | 0.226 | 0.645 | 0.409 | 0.678 |
| ReAct (Yao et al.) | 0.657 | 0.206 | 0.638 | 0.413 | 0.667 |
| VAT (Liu et al.) | 0.679 | 0.364 | 0.691 | 0.459 | 0.716 |
| ToT (Yao et al.) | 0.690 | 0.478 | 0.751 | 0.494 | 0.745 |
| FaithAct (Li et al.) | <u>0.703</u> | <u>0.536</u> | <u>0.772</u> | <u>0.515</u> | <u>0.775</u> |
| **MedFaithAgent (Qwen2.5-VL SFT)** | 0.709 | 0.516 | 0.809 | 0.553 | 0.811 |
| **MedFaithAgent (InternVL3 SFT)** | 0.727 | 0.535 | 0.819 | 0.568 | 0.818 |
| **MedFaithAgent (Qwen3-VL SFT)** | 0.739 | 0.554 | 0.828 | 0.581 | 0.826 |
| **MedFaithAgent (Qwen3.5-9B SFT)** | 0.755 | 0.572 | 0.831 | 0.596 | 0.832 |
| **MedFaithAgent (Qwen3-VL, GRPO)** | 0.756 | 0.577 | 0.845 | 0.595 | 0.839 |
| **MedFaithAgent (Qwen3.5-9B, GRPO)** | **0.764** | **0.595** | **0.853** | **0.612** | **0.849** |

### Out-of-Distribution Generalization (`PMC-VQA-test-clean`, $N = 2{,}000$)

| Method | Acc ($\uparrow$) | SM ($\uparrow$) | Suff ($\uparrow$) | Nec ($\uparrow$) | Faith ($\uparrow$) |
|---|---:|---:|---:|---:|---:|
| Vanilla | 0.549 | 0.118 | 0.468 | 0.264 | 0.415 |
| FaithAct | 0.597 | 0.462 | 0.718 | 0.448 | 0.726 |
| MedFaithAgent (Qwen3.5-9B, SFT) | 0.636 | 0.495 | 0.764 | 0.486 | 0.758 |
| **MedFaithAgent (Qwen3.5-9B, GRPO)** | **0.655** | **0.542** | **0.824** | **0.548** | **0.835** |

---

## Repository Structure

```text
MedFaithAgent/
├── docs/                        # CarePilot-style GitHub Pages website
├── medfaith/                    # Core verification, reward & RL modules
├── medxai_pipeline/             # Full causal verification pipeline (MedSAM/CLIP/orchestrator)
├── scripts/                     # End-to-end training, inference & evaluation scripts
├── configs/                     # YAML configs (curation, data, sft, grpo, eval)
└── tests/                       # Unit tests (pytest)
```

---

## Quick Start

```bash
git clone https://github.com/rishuSingh404/MedFaithAgent.git
cd MedFaithAgent
pip install -r requirements.txt
cp .env.example .env  # Add HF_TOKEN and DEEPINFRA_API_KEY

# Run unit tests
python -m pytest tests/ -v

# Training & evaluation
python scripts/01_sft_train.py
python scripts/02_grpo_train.py
python scripts/05_run_inference_ours.py --model <checkpoint_path> --tag grpo
python scripts/06_eval_all.py --all --results-dir results/ --output-dir eval_results/
python scripts/07_build_table.py --eval-dir eval_results/
```

---

## Citation

```bibtex
@misc{ghosh2026medfaithagent,
  title={MedFaithAgent: Causally Faithful Medical VLM Explanations via Verification and Distillation},
  author={Akash Ghosh and Rishu Kumar Singh and Jinghui Zhang and Lang Gao and Priti Singh and Suvrankar Datta and Chirag Agarwal and Sriparna Saha and Xiuying Chen},
  year={2026},
  eprint={26XX.XXXXX},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```

## License

This project is licensed under the [MIT License](LICENSE). Research use only; not validated or cleared for clinical diagnosis.
