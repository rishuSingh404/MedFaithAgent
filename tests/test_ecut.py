import unittest
import numpy as np
from PIL import Image
from medfaith.verification.ecut import ECUTVerifier


class TestECUT(unittest.TestCase):
    def test_ecut_significance_calculation(self):
        verifier = ECUTVerifier(num_null_samples=10, significance_threshold=0.10)
        image = Image.new("RGB", (200, 200), color=(100, 100, 100))
        mask = np.zeros((200, 200), dtype=bool)
        mask[50:100, 50:100] = True

        res = verifier.test_candidate(
            image=image,
            mask=mask,
            question="Is the heart enlarged?",
            answer="No",
            initial_p0=0.85
        )

        self.assertIn("delta_observed", res)
        self.assertIn("p_value", res)
        self.assertIn("passes_ecut", res)
        self.assertTrue(0.0 <= res["p_value"] <= 1.0)
        self.assertEqual(len(res["null_deltas"]), 10)


if __name__ == "__main__":
    unittest.main()
