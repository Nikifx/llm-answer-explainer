"""Model loading utilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class ModelBundle:
    model_name: str
    tokenizer: object
    model: object
    device: str


def get_best_device() -> str:
    """Return the best available torch device name."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_torch_dtype(device: str, dtype_mode: str = "auto"):
    """Choose dtype for model loading."""
    if dtype_mode == "float32":
        return torch.float32
    if dtype_mode == "float16":
        return torch.float16
    if dtype_mode == "bfloat16":
        return torch.bfloat16

    # auto
    if device == "cuda":
        # float16 is broadly supported on Kaggle T4/P100 and consumer GPUs.
        return torch.float16
    return torch.float32


def load_model_bundle(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    device: str | None = None,
    dtype_mode: str = "auto",
) -> ModelBundle:
    """Load tokenizer and causal LM.

    The default model is small enough for Kaggle/consumer GPUs, while still
    being an instruction-tuned LLM.
    """
    device = device or get_best_device()
    torch_dtype = get_torch_dtype(device, dtype_mode)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()

    return ModelBundle(
        model_name=model_name,
        tokenizer=tokenizer,
        model=model,
        device=device,
    )
