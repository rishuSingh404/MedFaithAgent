import unittest
from medfaith.distillation.rewards import MultiObjectiveRewardEngine


class TestRewards(unittest.TestCase):
    def test_format_reward_scoring(self):
        engine = MultiObjectiveRewardEngine()

        valid_completion = (
            "Concepts: Lung Consolidation, Left Lower Lobe, Pleural Effusion, Costophrenic Sulcus\n"
            "Chain-of-Thought: I observe dense consolidation in the left lower lung zone with blunting "
            "of the costophrenic sulcus. I also note pleural effusion contributing to volume loss. "
            "These findings are consistent with acute bacterial pneumonia and causally support the diagnosis."
        )
        score_valid = engine.compute_format_reward(valid_completion)
        self.assertGreaterEqual(score_valid, 0.85)

        invalid_completion = "Answer: Yes."
        score_invalid = engine.compute_format_reward(invalid_completion)
        self.assertEqual(score_invalid, 0.0)

    def test_multi_objective_reward_decomposition(self):
        engine = MultiObjectiveRewardEngine(
            lambda_format=0.10,
            lambda_faith=0.25,
            lambda_causal=0.35,
            lambda_quality=0.30
        )
        sample_text = (
            "Concepts: Ventricles, Cortex, Brainstem, Skull\n"
            "Chain-of-Thought: I observe symmetrical ventricles and preserved cortical grey-white differentiation."
        )
        res = engine.compute_rewards("Is scan normal?", "Yes", sample_text)

        self.assertIn("r_total", res)
        self.assertIn("r_format", res)
        self.assertIn("r_faith", res)
        self.assertIn("r_causal", res)
        self.assertIn("r_quality", res)
        self.assertTrue(0.0 <= res["r_total"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
