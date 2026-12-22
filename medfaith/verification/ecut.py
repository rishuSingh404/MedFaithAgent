"""
ecut.py — Evidence-based Counterfactual Understanding Test (Stage 2)
===================================================================
Evaluates whether removing a candidate region alters prediction confidence
beyond random perturbations using an empirical null distribution:

    p_i = (1 + sum_{k=1}^K I(|Delta_i^(k)| >= |Delta_i|)) / (K + 1)

Threshold: Retain candidate only if p_i < 0.10.
"""

from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from PIL import Image, ImageFilter


class ECUTVerifier:
    """Performs counterfactual inpainting and significance-calibrated necessity testing."""

    def __init__(
        self,
        frozen_vlm=None,
        num_null_samples: int = 10,
        significance_threshold: float = 0.10
    ):
        self.frozen_vlm = frozen_vlm
        self.num_null_samples = num_null_samples
        self.significance_threshold = significance_threshold

    def inpaint_region(self, image: Image.Image, mask: np.ndarray) -> Image.Image:
        """
        Removes the candidate concept region using resolution-robust inpainting
        (approximated via regional Gaussian blur and mean boundary interpolation).
        """
        img_arr = np.array(image).copy()
        blurred = image.filter(ImageFilter.GaussianBlur(radius=15))
        blurred_arr = np.array(blurred)

        # Replace masked region with smooth background
        img_arr[mask] = blurred_arr[mask]
        return Image.fromarray(img_arr)

    def sample_random_null_mask(self, image_size: Tuple[int, int], target_area: int) -> np.ndarray:
        """Samples a random spatial region with identical area to construct the local null."""
        w, h = image_size
        aspect_ratio = np.random.uniform(0.5, 2.0)
        box_h = int(np.clip(np.sqrt(target_area / aspect_ratio), 10, h - 5))
        box_w = int(np.clip(target_area / box_h, 10, w - 5))

        y1 = np.random.randint(0, max(1, h - box_h))
        x1 = np.random.randint(0, max(1, w - box_w))

        mask = np.zeros((h, w), dtype=bool)
        mask[y1:y1 + box_h, x1:x1 + box_w] = True
        return mask

    def measure_confidence(self, image: Image.Image, question: str, answer: str) -> float:
        """Queries the frozen clinical VLM for prediction confidence P(a | I, q)."""
        if self.frozen_vlm is not None:
            return self.frozen_vlm.get_answer_confidence(image, question, answer)
        # Default baseline confidence
        return 0.85

    def test_candidate(
        self,
        image: Image.Image,
        mask: np.ndarray,
        question: str,
        answer: str,
        initial_p0: float
    ) -> Dict[str, Any]:
        """
        Executes ECUT for an individual concept:
        1. Inpaint candidate region -> measure Delta_i = P0 - P_i^cf
        2. Inpaint K random equal-area regions -> measure Delta_i^(k)
        3. Compute empirical p-value under the null
        """
        w, h = image.size
        target_area = int(np.sum(mask))

        # 1. Candidate intervention
        inpainted_img = self.inpaint_region(image, mask)
        p_cf = self.measure_confidence(inpainted_img, question, answer)
        delta_observed = initial_p0 - p_cf

        # 2. Null distribution interventions (K samples)
        null_deltas = []
        for _ in range(self.num_null_samples):
            null_mask = self.sample_random_null_mask((w, h), target_area)
            null_inpainted = self.inpaint_region(image, null_mask)
            p_null = self.measure_confidence(null_inpainted, question, answer)
            null_deltas.append(abs(initial_p0 - p_null))

        # 3. Empirical p-value calculation (Eq. 1 in paper)
        k_exceeding = sum(1 for d in null_deltas if d >= abs(delta_observed))
        p_value = (1 + k_exceeding) / (self.num_null_samples + 1)

        passes_ecut = (p_value < self.significance_threshold)

        return {
            "delta_observed": float(delta_observed),
            "p_value": float(p_value),
            "passes_ecut": passes_ecut,
            "null_deltas": [float(d) for d in null_deltas]
        }
