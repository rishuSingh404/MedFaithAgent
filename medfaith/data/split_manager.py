"""
split_manager.py — Deterministic partition manager for MedFaith-Bench
====================================================================
Manages the 1,791 clean VQA-RAD training partition:
  - SFT Partition  (60%): 1,075 samples
  - GRPO Partition (40%): 716 samples
  - Test Partition: 451 samples
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple


class SplitManager:
    """Manages deterministic sample splitting for SFT and GRPO training."""

    def __init__(self, split_file: str = "configs/split_indices.json", seed: int = 42, sft_ratio: float = 0.60):
        self.split_file = Path(split_file)
        self.seed = seed
        self.sft_ratio = sft_ratio
        self._splits = None

    def load_or_create(self, total_train: int = 1791, total_test: int = 451) -> Dict[str, List[int]]:
        """Load split indices from file or create a deterministic partition matching MedFaith-Bench."""
        if self.split_file.exists():
            with open(self.split_file, "r") as f:
                self._splits = json.load(f)
            return self._splits

        indices = list(range(total_train))
        rng = random.Random(self.seed)
        rng.shuffle(indices)

        sft_indices = sorted(indices[:1075])
        grpo_indices = sorted(indices[1075:1791])
        test_indices = list(range(total_train, total_train + total_test))

        self._splits = {
            "sft": sft_indices,
            "grpo": grpo_indices,
            "test": test_indices,
            "train_total": total_train,
            "test_total": total_test,
            "total": total_train + total_test,
            "seed": self.seed
        }

        self.split_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.split_file, "w") as f:
            json.dump(self._splits, f, indent=2)

        return self._splits

    @property
    def sft_indices(self) -> List[int]:
        if not self._splits:
            self.load_or_create()
        return self._splits["sft"]

    @property
    def grpo_indices(self) -> List[int]:
        if not self._splits:
            self.load_or_create()
        return self._splits["grpo"]

    @property
    def rl_indices(self) -> List[int]:
        """Alias for grpo_indices (Stage 2 RL split)."""
        return self.grpo_indices

    @property
    def test_indices(self) -> List[int]:
        """451 held-out test partition samples."""
        if not self._splits:
            self.load_or_create()
        return self._splits.get("test", list(range(1791, 1791 + 451)))
