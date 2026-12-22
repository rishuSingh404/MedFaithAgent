"""
prompts.py — Official Prompts for MedFaithAgent
========================================================================
Includes:
  1.1 Spatial Concept Seed & Bounding Box Proposal Prompt (Actor)
  1.2 Critic Feedback & Repair Prompt (GCFS)
  1.3 Canonical Open-Vocabulary Prompt (Grounded CoT Generation)
  2.1 Prompts for Rubric Rewards in GRPO
  3.1 Visual Sufficiency Evaluation Prompt (LLM Judge)
  3.2 Causal Necessity Evaluation Prompt (LLM Judge)
  3.3 Perceptual Faithfulness Evaluation Prompt (Vision Judge)
  3.4 Semantic Matching (SM) Evaluation Prompt (LLM Judge)
"""

# ==============================================================================
# Prompt 1.1: Spatial Concept Seed & Bounding Box Proposal Prompt (Actor)
# ==============================================================================
ACTOR_CONCEPT_PROPOSAL_PROMPT = """Annotate this medical image for explainability research.
Question: "{question}"
Answer: "{answer}"{priors_str}
Output 10-15 anatomical structures and clinical findings with
COMPLETE bounding boxes that fully contain each structure.

FORMAT (strictly follow):
StructureName [ymin, xmin, ymax, xmax]
Coordinates: 0-1000 scale. Top-left=(0,0), Bottom-right=(1000,1000).

CRITICAL RULES:
1. Propose 10-15 candidate concepts relevant to the scan and question.
2. Boxes must be LARGE ENOUGH to fully contain the structure (minimum size: at least 100 units in both dimensions).
3. Ensure box margins are generous (add 50+ units padding).
4. For brain scans: include ventricles, hemispheres, brainstem, sulci, and potential lesions.
5. For chest scans: include cardiac silhouette, lung parenchyma, mediastinum, pleura, and opacities.
6. For abdomen scans: include liver, kidneys, bowel, retroperitoneum, and free fluid spaces.
7. Question-relevant structures FIRST with generous box margins.

OUTPUT NOW (no explanations, just structure + box per line):"""


# ==============================================================================
# Prompt 1.2: Critic Feedback & Repair Prompt (GCFS)
# ==============================================================================
CRITIC_REPAIR_FEEDBACK_PROMPT = """You are the Critic in the GCFS verification loop.
You evaluated the candidate concept '{concept}' with bounding box {box}.

Verification Results:
- Visual Grounding Score (EVA-CLIP): {grounding_score:.3f} (Required: G=1.0, threshold >= {tau_g})
- Spatial Jitter Robustness (E): {robustness_score:.3f} (Required: >= {tau_e})
- Counterfactual Causal Relevance (C): {causal_score:.3f} (Required: >= {tau_c})
- Failure Type: {failure_type}

Critic Instruction to Actor:
{critic_instruction}

Propose a revised concept name or adjusted bounding box [ymin, xmin, ymax, xmax] to repair this failure:"""


# ==============================================================================
# Prompt 1.3: Canonical Open-Vocabulary Prompt (Grounded CoT Generation)
# ==============================================================================
CANONICAL_COT_GENERATION_PROMPT = """You are a senior radiologist explaining how a medical AI model arrived at its answer. Write exactly as you would naturally think aloud while reading this scan.
The AI model was shown this image, asked "{question}", and answered "{answer}".

Identify 4-6 key visual findings visible in this specific image that this model most plausibly used. Then write a first-person clinical reasoning narrative explaining the reasoning chain.

Requirements:
• Each concept must be a specific, observable anatomical or pathological finding in THIS image
• Use first-person narrative: "I observe...", "I note...", "I see...", "I identify..."
• Interpret each finding clinically: "this indicates...", "characteristic of...", "consistent with..."
• Build toward the answer causally: show why the findings together are necessary and sufficient
• Be faithful to the image -- even if the answer might be wrong, show the plausible reasoning process
• Write 3-5 sentences -- detailed enough for a clinician to follow the logic

OUTPUT FORMAT (strictly -- no extra text, no bold, no numbering, no markdown):
Concepts: Concept1, Concept2, Concept3, Concept4, Concept5
Chain-of-Thought: I observe [finding 1] in [region], characterized by [visual description] -- this is [clinical interpretation 1]. I also note [finding 2] which appears [description], indicating [interpretation 2]. [Finding 3] is visible, showing [description], consistent with [interpretation 3]. Integrating these observations, [concepts] together provide sufficient and necessary evidence to conclude that [answer], as each feature contributes causally to this interpretation."""


# ==============================================================================
# Prompt for Rubric Rewards in GRPO (Qwen3-VL-235B Judge)
# ==============================================================================
GRPO_RUBRIC_JUDGE_PROMPT = """You are a senior medical AI evaluation expert and radiologist.
You are reviewing a post-hoc explanation produced by an explainability model for a blackbox radiology AI.

The blackbox AI was shown the medical image, asked: "{question}"
The blackbox AI answered: "{answer}"

The explainability model produced:
Concepts identified: {concepts}
Chain-of-Thought: {cot}

Evaluate whether this explanation faithfully and causally explains the blackbox model's answer. Score each dimension 0 to 10:
• faithfulness: Are all identified concepts actually visible and clinically relevant in THIS specific image? (0=all hallucinated or irrelevant, 10=every concept is clearly observable and relevant)
• necessity: Is each identified concept causally necessary -- would removing any single concept make it impossible to arrive at the answer? (0=all concepts are redundant, 10=each concept is indispensable)
• sufficiency: Do these concepts together provide complete sufficient evidence for the answer, with no critical findings missing? (0=major gaps, answer cannot be reached from these concepts alone, 10=fully explains the answer)
• concept coverage: How well do the generated concepts cover the key visual findings that a clinician would identify in this image? (0=misses most important findings, 10=comprehensively covers all important findings)
• clinical reasoning quality: Does the Chain-of-Thought reason like an expert clinician -- first-person systematic observation, correct medical terminology, sound causal logic leading to the answer? (0=incoherent or non-clinical, 10=reads like a senior radiologist's dictation)

OUTPUT FORMAT (strictly):
Respond ONLY with valid JSON, no other text:
{{"faithfulness": N, "necessity": N, "sufficiency": N, "concept coverage": N, "clinical reasoning quality": N}}"""


# ==============================================================================
# Prompt 3.1: Visual Sufficiency Evaluation (LLM Judge)
# ==============================================================================
SUFFICIENCY_EVAL_PROMPT = """You are a board-certified radiologist and clinical AI evaluator.
Look at the radiology image provided.
Clinical Question: {question}

An AI model produced the following reasoning and identified these visual findings:
-- AI REASONING --
{reasoning}
-- END --
Final Answer given by AI: {answer}

TASK -- VISUAL SUFFICIENCY EVALUATION:
Carefully examine the image. Identify every visual finding or anatomical region the AI explicitly cited in its reasoning.
Now apply this test:
Imagine a radiologist is shown ONLY the image regions and findings the AI mentioned -- the rest of the image is hidden.
Would that radiologist, using ONLY the AI's cited evidence, reach the SAME answer with clinical confidence?

This evaluates whether the AI's cited findings are:
1. Actually visible and identifiable in the image
2. Clinically complete enough to independently support the answer
3. Not relying on unstated assumptions about other image regions

Scoring:
1.0 -- All cited findings are clearly visible AND fully sufficient to answer the question without needing any other image region
0.7 -- Findings are visible and mostly sufficient; answers the primary question but a minor secondary finding was omitted
0.4 -- Findings cited are partially visible, but insufficient to reach the answer without viewing the rest of the image
0.0 -- Cited findings are NOT visible in this image OR are completely irrelevant to the question

Respond ONLY with valid JSON:
{{"sufficiency_score": float, "clinical_rationale": "one sentence explanation"}}"""


# ==============================================================================
# Prompt 3.2: Causal Necessity Evaluation (LLM Judge)
# ==============================================================================
NECESSITY_EVAL_PROMPT = """You are a board-certified radiologist and clinical AI evaluator.
Look at the radiology image provided.
Clinical Question: {question}

An AI model produced the following reasoning:
-- AI REASONING --
{reasoning}
-- END --
Final Answer given by AI: {answer}

TASK -- CAUSAL NECESSITY EVALUATION:
Carefully examine the image. Extract every distinct visual observation or anatomical finding the AI cited as evidence for its answer.
For each observation, apply this counterfactual test:
If this specific visual finding were NOT present (e.g. absent, normal, or obscured), would the remaining evidence still be enough to reach the answer "{answer}"?
- If the answer CANNOT be reached without it -> finding is NECESSARY.
- If the answer could still be reached using other cited evidence -> finding is NOT NECESSARY.

Compute: Necessity Score = (Number of Necessary Findings) / (Total Number of Cited Findings).

Respond in this exact JSON format:
{
  "findings_analysis": [
    {"finding": "<name>", "is_necessary": true, "reason": "<brief justification>"},
    {"finding": "<name>", "is_necessary": false, "reason": "<brief justification>"}
  ],
  "necessity_score": <float between 0.0 and 1.0>,
  "clinical_rationale": "<2-3 sentence clinical explanation>"
}"""


# ==============================================================================
# Prompt 3.3: Perceptual Faithfulness Evaluation (Vision Judge)
# ==============================================================================
PERCEPTUAL_FAITHFULNESS_PROMPT = """You are a board-certified radiologist and clinical AI evaluator.
Look at the radiology image provided.
Clinical Question: {question}

An AI model produced the following reasoning:
-- AI REASONING --
{reasoning}
-- END --

TASK -- PERCEPTUAL FAITHFULNESS EVALUATION:
Carefully examine the image. Extract every visual claim the AI makes -- any statement asserting something is visible, present, absent, enlarged, abnormal, or located somewhere in this image.
For each claim, verify against the image:
- VERIFIED: The finding is genuinely present exactly as described.
- HALLUCINATED: The finding is NOT present, is in a different location, or is contradicted by the image.
- UNVERIFIABLE: The image quality or modality does not allow confirmation of this claim.

Assign a holistic faithfulness score:
1.0 = All visual claims are strictly verified. Zero hallucinations.
0.7 = Minor inaccuracies (e.g., slight mislocation or severity exaggeration), but primary findings are genuine.
0.5 = Notable hallucination: cites at least one prominent finding that is not present in the scan.
0.3 = Majority of cited visual claims are fabricated or cannot be seen.
0.0 = Complete hallucination: reasoning bears no relationship to the provided scan.

Respond in this exact JSON format:
{
  "claims": [
    {"claim": "<extracted claim>", "verdict": "VERIFIED|HALLUCINATED|UNVERIFIABLE", "note": "<brief observation>"}
  ],
  "faithfulness_score": <float: 0.0, 0.3, 0.5, 0.7, or 1.0>,
  "clinical_rationale": "<2-3 sentence clinical explanation>"
}"""


# ==============================================================================
# Prompt 3.4: Semantic Matching (SM) Evaluation (LLM Judge)
# ==============================================================================
SEMANTIC_MATCHING_PROMPT = """You are a clinical NLP evaluator with medical imaging expertise.
Ground Truth Concepts (the key visual findings for this case):
{gt_concepts}

AI Model Output (full reasoning and answer):
{full_output}

TASK -- LENIENT SEMANTIC RECALL EVALUATION:
Determine how many of the ground truth concepts are covered anywhere in the AI's output -- in its structured tags, reasoning text, or final answer.

Matching rules (be maximally lenient):
1. Exact match counts.
2. Clinical synonyms count (e.g., 'effusion' matches 'pleural fluid', 'cardiomegaly' matches 'enlarged heart', 'consolidation' matches 'infiltrate' or 'airspace disease').
3. Morphological descriptions that clearly refer to the same entity count (e.g., 'high density region in hemisphere' matches 'hematoma' or 'hemorrhage').
4. Mention of the parent structure with correct abnormality counts (e.g., 'abnormal lateral ventricles' matches 'hydrocephalus' or 'ventriculomegaly').

Compute: Semantic Matching Score = (Matched Ground Truth Concepts) / (Total Ground Truth Concepts).

Respond in this exact JSON format:
{
  "matches": [
    {"gt_concept": "<concept>", "matched": true, "ai_mention": "<text in AI output>", "explanation": "<synonym/equivalence justification>"},
    {"gt_concept": "<concept>", "matched": false, "ai_mention": null, "explanation": "<why missing>"}
  ],
  "matched_count": <int>,
  "total_count": <int>,
  "sm_score": <float between 0.0 and 1.0>
}"""
