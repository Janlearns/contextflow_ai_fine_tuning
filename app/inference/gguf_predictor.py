"""Predictor untuk server kecil tanpa PyTorch (Streamlit Community Cloud): adapter yang sama, dijalankan llama.cpp di CPU."""
import os
import threading
from functools import lru_cache

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

from app.preprocessing.formatter import build_inference_prompt
from app.utils.config import config

LORA_PATH = os.path.join(config.OUTPUT_MODEL_DIR, "contextflow-lora.gguf")

# Satu model dipakai bersama semua pengunjung, dan llama.cpp hanya bisa menjawab satu per satu.
_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_model() -> Llama:
    base = hf_hub_download("TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF", "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
    return Llama(base, lora_path=LORA_PATH, n_ctx=2048, n_threads=2, last_n_tokens_size=2048, verbose=False)


class ContextFlowPredictor:
    is_finetuned = True

    def __init__(self):
        with _lock:
            self.model = _load_model()

    def predict(
        self,
        instruction: str,
        context: str = "",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        task_type: str = "auto",
    ) -> str:
        with _lock:
            output = self.model.create_completion(
                build_inference_prompt(instruction, context, task_type),
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                # top_k dan min_p mengikuti default transformers di predictor.py.
                top_k=50,
                min_p=0.0,
                repeat_penalty=1.2,
                stop=["<|system|>", "<|user|>", "<|assistant|>"],
            )
        return output["choices"][0]["text"].strip()

    def get_status(self) -> str:
        return f"✅ Fine-tuned model: {LORA_PATH}"
