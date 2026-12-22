import unittest
from PIL import Image
from medfaith.verification.gcfs import GCFSActorCritic


class TestGCFS(unittest.TestCase):
    def test_gcfs_gates_pass(self):
        gcfs = GCFSActorCritic(tau_g=1.0, tau_e=0.50, tau_c=0.05)
        # Passes: G=1.0 (score >= 0.70), E >= 0.50, C >= 0.05
        passes, f_type, msg = gcfs.evaluate_gates(grounding_score=0.85, robustness_score=0.75, causal_drop=0.12)
        self.assertTrue(passes)
        self.assertEqual(f_type, "None")

    def test_gcfs_gates_failure_detection(self):
        gcfs = GCFSActorCritic(tau_g=1.0, tau_e=0.50, tau_c=0.05)
        
        # Grounding failure
        p1, f1, _ = gcfs.evaluate_gates(grounding_score=0.30, robustness_score=0.75, causal_drop=0.12)
        self.assertFalse(p1)
        self.assertIn("Grounding", f1)

        # Robustness failure
        p2, f2, _ = gcfs.evaluate_gates(grounding_score=0.85, robustness_score=0.25, causal_drop=0.12)
        self.assertFalse(p2)
        self.assertIn("Spatial", f2)

        # Causal failure
        p3, f3, _ = gcfs.evaluate_gates(grounding_score=0.85, robustness_score=0.75, causal_drop=0.01)
        self.assertFalse(p3)
        self.assertIn("Causal", f3)


if __name__ == "__main__":
    unittest.main()
