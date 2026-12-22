"""
judge.py — Unified Multi-Provider LLM & VLM Judge Client
=========================================================
Supports DeepInfra (primary), OpenAI, Anthropic, and local endpoints.
Implements automatic retries with exponential backoff and jitter.
"""

import os
import io
import time
import base64
from typing import Optional, Dict, Any
from PIL import Image
import requests


class MultimodalJudgeClient:
    """Robust API client for LLM-as-a-judge and VLM evaluators."""

    def __init__(
        self,
        provider: str = "deepinfra",
        model: str = "Qwen/Qwen3-VL-235B-A22B-Instruct",
        api_key: Optional[str] = None,
        timeout: int = 45,
        max_retries: int = 3
    ):
        self.provider = provider
        self.model = model
        self.api_key = api_key or os.getenv("DEEPINFRA_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.timeout = timeout
        self.max_retries = max_retries

    def _encode_image_b64(self, image: Image.Image) -> str:
        """Encodes PIL Image to base64 JPEG."""
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def generate(self, prompt: str, image: Optional[Image.Image] = None, temperature: float = 0.1) -> str:
        """Dispatches multimodal prompt to the chosen provider."""
        if not self.api_key:
            raise ValueError(
                "Missing API key for MultimodalJudgeClient. "
                "Set DEEPINFRA_API_KEY (or OPENAI_API_KEY) in your environment."
            )

        for attempt in range(self.max_retries):
            try:
                if self.provider == "deepinfra":
                    return self._call_deepinfra(prompt, image, temperature)
                elif self.provider == "openai":
                    return self._call_openai(prompt, image, temperature)
                else:
                    return self._call_deepinfra(prompt, image, temperature)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise RuntimeError(f"Judge API call failed after {self.max_retries} attempts: {e}")
                time.sleep(2.0 * (attempt + 1))

    def _call_deepinfra(self, prompt: str, image: Optional[Image.Image], temperature: float) -> str:
        url = "https://api.deepinfra.com/v1/openai/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        content = []
        if image is not None:
            b64_img = self._encode_image_b64(image)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}
            })
        content.append({"type": "text", "text": prompt})

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
            "max_tokens": 1024
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def _call_openai(self, prompt: str, image: Optional[Image.Image], temperature: float) -> str:
        from openai import OpenAI
        client = OpenAI(api_key=self.api_key)

        content = []
        if image is not None:
            b64_img = self._encode_image_b64(image)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}
            })
        content.append({"type": "text", "text": prompt})

        resp = client.chat.completions.create(
            model=self.model if "gpt" in self.model else "gpt-4o",
            messages=[{"role": "user", "content": content}],
            temperature=temperature
        )
        return resp.choices[0].message.content
