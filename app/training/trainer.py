import os
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    EarlyStoppingCallback,
)

# pyrefly: ignore [missing-import]
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)

# pyrefly: ignore [missing-import]
from trl import SFTTrainer
# pyrefly: ignore [missing-import]
from datasets import Dataset

from app.utils.config import config
from app.utils.logger import logger


def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    return tokenizer


def load_base_model(model_name: str):
    is_cuda = torch.cuda.is_available()

    if is_cuda:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map={"": 0},
            trust_remote_code=True,
        )

        logger.info("Loaded with fp16 on GPU")

    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )

        logger.info("Loaded with fp32 on CPU")

    logger.info(
        f"Model parameters: {model.num_parameters():,}"
    )

    return model


def apply_lora(model):
    """
    Apply LoRA adapter ke model.
    
    Perubahan dari versi sebelumnya:
    - Tambah target_modules: gate_proj, up_proj, down_proj (MLP layers)
      → Model bisa belajar representasi yang lebih kaya, bukan hanya attention pattern.
      Ini penting agar model bisa membedakan format output company vs chatbot.
    - lora_alpha dinaikkan ke 64 (2x dari r=32 ratio)
      → Learning signal lebih kuat per update step.
    - lora_dropout 0.05 (dari 0.1)
      → Kurangi dropout karena kita sudah punya LR rendah, terlalu banyak regularization
        justru bikin model gagal belajar nuansa format.
    """
    lora_config = LoraConfig(
        r=32,              # Dinaikkan dari 16: lebih banyak kapasitas untuk task-specific patterns
        lora_alpha=64,     # 2x r untuk scaling yang seimbang
        target_modules=[
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            # MLP layers — BARU: membantu model belajar representasi konten
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.05,  # Diturunkan dari 0.1: LR sudah rendah, jangan over-regularize
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    for _, param in model.named_parameters():
        if param.requires_grad:
            param.data = param.data.float()

    model.print_trainable_parameters()

    return model


def get_training_args(output_dir: str):
    """
    Training arguments yang sudah dioptimasi.
    
    Perubahan kunci:
    - gradient_accumulation_steps=16 (dari 8): effective batch size lebih besar → gradient stabil
    - warmup_ratio=0.1 (dari 0.05): model butuh warmup lebih panjang dengan LR rendah
    - weight_decay=0.01: regularization ringan
    - eval_steps=100 (dari 200): evaluasi lebih sering untuk early stopping yang lebih responsif
    - fp16=True jika CUDA tersedia: training lebih cepat
    """
    is_cuda = torch.cuda.is_available()
    
    return TrainingArguments(
        output_dir=output_dir,

        num_train_epochs=config.NUM_EPOCHS,

        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,

        
        gradient_accumulation_steps=16,

        learning_rate=config.LEARNING_RATE,

        lr_scheduler_type="cosine",
        warmup_ratio=0.1,        
        weight_decay=0.01,

        fp16=is_cuda,           
        bf16=False,

        logging_steps=10,

        eval_strategy="steps",
        eval_steps=100,         

        save_steps=100,
        save_total_limit=3,      

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        report_to="none",

        optim="adamw_torch",

        seed=42,

        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        
        # Gradient clipping — mencegah gradient explosion
        max_grad_norm=1.0,
    )


def run_training(
    train_dataset: Dataset,
    val_dataset: Dataset,
    model_name: str = None,
    output_dir: str = None,
):
    model_name = model_name or config.BASE_MODEL
    output_dir = output_dir or config.OUTPUT_MODEL_DIR

    logger.info(
        f"=== Starting Fine-Tuning: {model_name} ==="
    )
    logger.info(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    logger.info(f"LR: {config.LEARNING_RATE} | Epochs: {config.NUM_EPOCHS} | MaxSeqLen: {config.MAX_SEQ_LENGTH}")

    tokenizer = load_tokenizer(model_name)

    model = load_base_model(model_name)

    model = apply_lora(model)

    training_args = get_training_args(output_dir)

    trainer = SFTTrainer(
        model=model,
        args=training_args,

        train_dataset=train_dataset,
        eval_dataset=val_dataset,

        tokenizer=tokenizer,

        dataset_text_field="text",

        max_seq_length=config.MAX_SEQ_LENGTH,

        packing=False,

        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=5  # Dinaikkan dari 3: model butuh waktu belajar pola baru
            )
        ],
    )

    logger.info("Training started...")

    trainer.train(resume_from_checkpoint=True)

    logger.info(
        f"Saving model to {output_dir}"
    )

    trainer.save_model(output_dir)

    tokenizer.save_pretrained(output_dir)

    for f in os.listdir(output_dir):
        path = os.path.join(output_dir, f)

        if os.path.isfile(path):
            size = os.path.getsize(path)

            logger.info(
                f"{f}: {size / 1024 / 1024:.2f} MB"
            )

    logger.info(
        "=== Training Complete ==="
    )

    return trainer