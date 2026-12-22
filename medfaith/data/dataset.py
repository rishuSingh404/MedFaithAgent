"""
dataset.py — Dataset loaders for MedFaith-Bench, VQA-RAD, SLAKE, and PathVQA
============================================================================
Handles image preprocessing, prompt formatting, and multi-split indexing.
"""

import os
import json
from typing import Dict, Any, List, Optional
from PIL import Image
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None
    class Dataset:
        pass

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None


class MedFaithDataset(Dataset):
    """PyTorch Dataset for MedFaithAgent training and evaluation."""

    def __init__(
        self,
        data_source: Any,
        split_type: str = "train",
        indices: Optional[List[int]] = None,
        image_key: str = "image",
        question_key: str = "question",
        answer_key: str = "answer",
        concepts_key: str = "concepts",
        cot_key: str = "cot"
    ):
        """
        Args:
            data_source: HuggingFace Dataset, list of dicts, or path to JSON file.
            split_type: 'train', 'sft', 'grpo', or 'test'.
            indices: Optional subset indices to filter data.
        """
        if isinstance(data_source, str) and data_source.endswith(".json"):
            with open(data_source, "r", encoding="utf-8") as f:
                self.records = json.load(f)
        elif isinstance(data_source, list):
            self.records = data_source
        else:
            self.records = list(data_source)

        if indices is not None:
            self.records = [self.records[i] for i in indices if i < len(self.records)]

        self.split_type = split_type
        self.image_key = image_key
        self.question_key = question_key
        self.answer_key = answer_key
        self.concepts_key = concepts_key
        self.cot_key = cot_key

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.records[idx]

        # Extract image (PIL or path or base64)
        img = item.get(self.image_key)
        if isinstance(img, str) and os.path.exists(img):
            image = Image.open(img).convert("RGB")
        elif isinstance(img, Image.Image):
            image = img.convert("RGB")
        else:
            image = img

        question = item.get(self.question_key, "")
        answer = item.get(self.answer_key, "")
        concepts = item.get(self.concepts_key, [])
        cot = item.get(self.cot_key, "")

        # Format concepts list string
        if isinstance(concepts, list):
            concepts_str = ", ".join(concepts)
        else:
            concepts_str = str(concepts)

        target_text = f"Concepts: {concepts_str}\nChain-of-Thought: {cot}"

        return {
            "index": idx,
            "image": image,
            "question": question,
            "answer": answer,
            "concepts": concepts,
            "concepts_str": concepts_str,
            "cot": cot,
            "target_text": target_text,
            "raw_item": item
        }


def load_benchmark_dataset(
    benchmark_name: str = "vqa_rad",
    split: str = "test",
    hf_token: Optional[str] = None
) -> MedFaithDataset:
    """Convenience loader for official benchmark datasets."""
    hf_paths = {
        "vqa_rad": "flaviagiammarino/vqa-rad",
        "slake": "BoLiu/SLAKE",
        "path_vqa": "flaviagiammarino/path-vqa"
    }

    if benchmark_name not in hf_paths:
        raise ValueError(f"Unknown benchmark: {benchmark_name}. Supported: {list(hf_paths.keys())}")

    path = hf_paths[benchmark_name]
    token = hf_token or os.getenv("HF_TOKEN")
    ds = load_dataset(path, split=split, token=token)
    return MedFaithDataset(ds, split_type=split)
