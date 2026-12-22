"""
student_model.py — Student VLM Initialization & LoRA Parameterization
======================================================================
Initializes Qwen2.5-VL-7B with 4-bit NF4 quantization and LoRA (r=32, alpha=32)
as specified in Section 3.3 and Appendix A.8.
"""

import os
from typing import Optional, Tuple, Any
try:
    import torch
except ImportError:
    torch = None

try:
    from transformers import (
        AutoModelForVision2Seq,
        AutoProcessor,
        BitsAndBytesConfig
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
except ImportError:
    pass


class StudentVLM:
    """Wrapper for the student medical VLM with PEFT / LoRA."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        lora_r: int = 32,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        use_4bit: bool = True,
        device_map: str = "auto"
    ):
        self.model_name = model_name
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.use_4bit = use_4bit
        self.device_map = device_map

        self.model = None
        self.processor = None

    def load(self) -> Tuple[Any, Any]:
        """Loads and prepares the quantized model and LoRA adapter."""
        bnb_config = None
        if self.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True
            )

        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )

        self.model = AutoModelForVision2Seq.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            device_map=self.device_map,
            trust_remote_code=True
        )

        if self.use_4bit:
            self.model = prepare_model_for_kbit_training(self.model)

        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ],
            bias="none",
            task_type="CAUSAL_LM"
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

        return self.model, self.processor
