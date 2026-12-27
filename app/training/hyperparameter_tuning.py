from dataclasses import dataclass
from typing import List
from app.utils.logger import logger


@dataclass
class HyperparamSet:
    learning_rate: float
    batch_size: int
    num_epochs: int
    lora_r: int
    lora_alpha: int
    max_seq_length: int
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.1
    lora_dropout: float = 0.05


# Grid yang sudah dioptimasi berdasarkan analisis task.md:
# - LR rendah (1e-5 ~ 5e-5) untuk format consistency
# - LoRA rank lebih tinggi (32+) untuk task-specific learning
# - Max seq length 512 minimum untuk company data
HYPERPARAMETER_GRID: List[HyperparamSet] = [
    # Trial 1: Baseline optimized (recommended)
    HyperparamSet(
        learning_rate=2e-5, batch_size=1, num_epochs=4,
        lora_r=32, lora_alpha=64, max_seq_length=512,
        gradient_accumulation_steps=16, warmup_ratio=0.1,
    ),
    # Trial 2: Higher rank, lower LR — more capacity, slower learning
    HyperparamSet(
        learning_rate=1e-5, batch_size=1, num_epochs=5,
        lora_r=64, lora_alpha=128, max_seq_length=512,
        gradient_accumulation_steps=16, warmup_ratio=0.1,
    ),
    # Trial 3: Moderate — balance between speed and quality
    HyperparamSet(
        learning_rate=3e-5, batch_size=1, num_epochs=3,
        lora_r=32, lora_alpha=64, max_seq_length=512,
        gradient_accumulation_steps=8, warmup_ratio=0.08,
    ),
]


def log_hyperparams(params: HyperparamSet, trial: int):
    logger.info(f"--- Trial {trial} ---")
    logger.info(f"LR: {params.learning_rate} | Batch: {params.batch_size} | Epochs: {params.num_epochs}")
    logger.info(f"LoRA r: {params.lora_r} | Alpha: {params.lora_alpha} | Seq len: {params.max_seq_length}")
    logger.info(f"Grad accum: {params.gradient_accumulation_steps} | Warmup: {params.warmup_ratio} | Dropout: {params.lora_dropout}")