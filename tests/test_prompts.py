import unittest
from medfaith.data.prompts import (
    ACTOR_CONCEPT_PROPOSAL_PROMPT,
    CRITIC_REPAIR_FEEDBACK_PROMPT,
    CANONICAL_COT_GENERATION_PROMPT,
    GRPO_RUBRIC_JUDGE_PROMPT
)


class TestPrompts(unittest.TestCase):
    def test_actor_prompt_formatting(self):
        p = ACTOR_CONCEPT_PROPOSAL_PROMPT.format(
            question="Is there pneumonia?",
            answer="Yes",
            priors_str="\nAnatomical Prior Guidance: Lung Parenchyma"
        )
        self.assertIn("Is there pneumonia?", p)
        self.assertIn("StructureName [ymin, xmin, ymax, xmax]", p)
        self.assertIn("Coordinates: 0-1000 scale", p)

    def test_critic_repair_prompt_formatting(self):
        p = CRITIC_REPAIR_FEEDBACK_PROMPT.format(
            concept="Lung Consolidation",
            box=[100, 200, 300, 400],
            grounding_score=0.45,
            tau_g=1.0,
            robustness_score=0.30,
            tau_e=0.50,
            causal_score=0.01,
            tau_c=0.05,
            failure_type="Grounding Failure (G)",
            critic_instruction="Re-ground concept."
        )
        self.assertIn("Lung Consolidation", p)
        self.assertIn("Grounding Failure (G)", p)


if __name__ == "__main__":
    unittest.main()
