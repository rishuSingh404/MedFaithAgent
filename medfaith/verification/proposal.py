"""
proposal.py — Concept Proposal & Bounding Box Generation (Stage 1)
==================================================================
Implements Actor-based proposal (Qwen2.5-VL-32B) guided by anatomical priors.
Follows Prompt 1.1 with [ymin, xmin, ymax, xmax] 0-1000 coordinate scale.
"""

import re
import os
from typing import List, Dict, Any, Optional
from PIL import Image
from ..data.prompts import ACTOR_CONCEPT_PROPOSAL_PROMPT
from ..data.radlex import extract_anatomical_priors


class ConceptProposer:
    """Actor that generates candidate visual concepts and approximate bounding boxes."""

    def __init__(
        self,
        api_client=None,
        model_name: str = "Qwen/Qwen2.5-VL-32B-Instruct",
        min_box_size: int = 100
    ):
        self.api_client = api_client
        self.model_name = model_name
        self.min_box_size = min_box_size

    def build_prompt(self, question: str, answer: str) -> str:
        """Constructs Prompt 1.1 with question-derived anatomical priors."""
        priors = extract_anatomical_priors(question)
        priors_str = f'\nAnatomical Prior Guidance: {", ".join(priors)}' if priors else ""
        return ACTOR_CONCEPT_PROPOSAL_PROMPT.format(
            question=question,
            answer=answer,
            priors_str=priors_str
        )

    def parse_proposals(self, response_text: str) -> List[Dict[str, Any]]:
        """
        Parses output in the format:
            StructureName [ymin, xmin, ymax, xmax]
        """
        proposals = []
        pattern = re.compile(r"([A-Za-z0-9\s\-_/]+)\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]")

        for line in response_text.splitlines():
            line = line.strip()
            match = pattern.search(line)
            if match:
                name = match.group(1).strip()
                ymin, xmin, ymax, xmax = map(int, match.groups()[1:])

                # Normalize / bound check to 0-1000
                ymin = max(0, min(1000, ymin))
                xmin = max(0, min(1000, xmin))
                ymax = max(ymin + 10, min(1000, ymax))
                xmax = max(xmin + 10, min(1000, xmax))

                proposals.append({
                    "concept": name,
                    "box": [ymin, xmin, ymax, xmax],
                    "area": (ymax - ymin) * (xmax - xmin)
                })

        return proposals

    def propose(self, image: Image.Image, question: str, answer: str) -> List[Dict[str, Any]]:
        """Runs the Actor proposal loop."""
        prompt = self.build_prompt(question, answer)

        if self.api_client is not None:
            raw_output = self.api_client.generate(image=image, prompt=prompt, model=self.model_name)
        else:
            # Deterministic heuristic fallback for offline testing or without API key
            priors = extract_anatomical_priors(question)
            candidates = priors[:6] if priors else ["Cardiac Silhouette", "Lung Parenchyma", "Mediastinum", "Diaphragm"]
            raw_output = "\n".join([
                f"{c} [{100 + i*120}, {150 + (i%2)*200}, {300 + i*120}, {450 + (i%2)*200}]"
                for i, c in enumerate(candidates)
            ])

        return self.parse_proposals(raw_output)
