import unittest
import numpy as np
from medfaith.distillation.grpo_trainer import GRPOTrainer, DrGRPOTrainer, GSPOTrainer


class TestDrGRPO(unittest.TestCase):
    def test_dr_grpo_advantage_normalization(self):
        trainer = DrGRPOTrainer(policy_model=None)
        rewards = [0.90, 0.85, 0.88, 0.70, 0.75, 0.80, 0.82, 0.65]

        advs = trainer.compute_dr_grpo_advantages(rewards)

        self.assertEqual(len(advs), len(rewards))
        self.assertFalse(np.isnan(advs).any())
        # The highest reward should yield the highest advantage
        max_idx = np.argmax(rewards)
        self.assertEqual(np.argmax(advs), max_idx)

    def test_gspo_advantage_computation(self):
        trainer = GSPOTrainer(policy_model=None)
        rewards = [0.90, 0.85, 0.88, 0.70, 0.75, 0.80, 0.82, 0.65]

        advs = trainer.compute_advantages(rewards)

        self.assertEqual(len(advs), len(rewards))
        self.assertFalse(np.isnan(advs).any())
        max_idx = np.argmax(rewards)
        self.assertEqual(np.argmax(advs), max_idx)


if __name__ == "__main__":
    unittest.main()
