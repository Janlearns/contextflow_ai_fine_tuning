import pandas as pd
# pyrefly: ignore [missing-import]
from datasets import Dataset
from app.utils.logger import logger
from app.preprocessing.cleaner import clean_text


# ═══════════════════════════════════════════════════════════════════════════
# Task-Specific System Prompts
# ═══════════════════════════════════════════════════════════════════════════
# Masalah utama model lama: satu system prompt generik untuk semua task,
# sehingga model bingung antara mode "chatbot umum" dan "company profile".
#
# Solusi: setiap tipe task punya system prompt sendiri yang MEMBATASI
# perilaku model agar output konsisten dengan harapan dataset.
# ═══════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT_COMPANY = (
    "You are a company profile summarizer. "
    "Given the company information in the context, write a brief company profile summary. "
    "Only use information provided in the context. Do not add any information that is not in the context. "
    "Do not mention CEO names, website URLs, or details not provided. "
    "Keep your response concise and factual."
)

SYSTEM_PROMPT_CHATBOT = (
    "You are a helpful assistant. "
    "Answer the user's question accurately and concisely."
)

SYSTEM_PROMPT_QA = (
    "You are a reading comprehension assistant. "
    "Answer the question based only on the given context. "
    "Keep your answer brief and to the point."
)


# ═══════════════════════════════════════════════════════════════════════════
# Template Prompt — Konsisten untuk training, inference, dan evaluasi
# ═══════════════════════════════════════════════════════════════════════════
# Format TinyLlama-Chat menggunakan <|system|>, <|user|>, <|assistant|>

def _build_text(system_prompt: str, instruction: str, context: str, response: str) -> str:
    """Build formatted training text dengan system prompt yang spesifik per task."""
    parts = [f"<|system|>\n{system_prompt}</s>"]
    
    # User turn: gabung instruction + context
    user_content = instruction
    if context and context.strip():
        user_content = f"{instruction}\n{context}"
    parts.append(f"<|user|>\n{user_content}</s>")
    
    # Assistant turn
    parts.append(f"<|assistant|>\n{response}</s>")
    
    return "\n".join(parts)


def build_inference_prompt(instruction: str, context: str = "", task_type: str = "auto") -> str:
    """
    Build prompt untuk inferensi. Dipakai oleh predictor.py dan evaluator.py.
    
    task_type:
      - "company": pakai SYSTEM_PROMPT_COMPANY
      - "chatbot": pakai SYSTEM_PROMPT_CHATBOT
      - "qa": pakai SYSTEM_PROMPT_QA
      - "auto": deteksi otomatis berdasarkan keyword
    """
    if task_type == "auto":
        task_type = detect_task_type(instruction, context)
    
    system_prompts = {
        "company": SYSTEM_PROMPT_COMPANY,
        "chatbot": SYSTEM_PROMPT_CHATBOT,
        "qa": SYSTEM_PROMPT_QA,
    }
    system_prompt = system_prompts.get(task_type, SYSTEM_PROMPT_CHATBOT)
    
    parts = [f"<|system|>\n{system_prompt}</s>"]
    
    user_content = instruction
    if context and context.strip():
        user_content = f"{instruction}\n{context}"
    parts.append(f"<|user|>\n{user_content}</s>")
    
    parts.append("<|assistant|>\n")
    
    return "\n".join(parts)


def detect_task_type(instruction: str, context: str = "") -> str:
    """
    Deteksi tipe task berdasarkan konten instruction dan context.
    Dipakai untuk auto-detect di inferensi.
    """
    text = (instruction + " " + context).lower()
    
    # Company indicators
    company_keywords = [
        "company", "perusahaan", "business", "founded", "revenue",
        "employees", "annual revenue", "legal type", "business category",
        "tell me about the company", "company profile", "headquartered",
        "located in", "sector",
    ]
    
    if any(kw in text for kw in company_keywords):
        return "company"
    
    # QA with context (reading comprehension style)
    if context and len(context) > 100:
        return "qa"
    
    return "chatbot"


# ═══════════════════════════════════════════════════════════════════════════
# Per-Source Formatters
# ═══════════════════════════════════════════════════════════════════════════

def format_dolly(sample: dict) -> dict:
    instruction = clean_text(sample.get("instruction", ""))
    context = clean_text(sample.get("context", ""))
    response = clean_text(sample.get("response", ""))
    return {
        "instruction": instruction,
        "input": context,
        "output": response,
        "text": _build_text(SYSTEM_PROMPT_CHATBOT, instruction, context, response),
        "source": "dolly"
    }


def format_alpaca(sample: dict) -> dict:
    instruction = clean_text(sample.get("instruction", ""))
    context = clean_text(sample.get("input", ""))
    response = clean_text(sample.get("output", ""))
    return {
        "instruction": instruction,
        "input": context,
        "output": response,
        "text": _build_text(SYSTEM_PROMPT_CHATBOT, instruction, context, response),
        "source": "alpaca"
    }


def format_openassistant(sample: dict) -> dict:
    """
    Format OpenAssistant oasst1 dataset.
    
    Setelah di-pair di loader, kolom yang tersedia:
      - instruction: teks pertanyaan dari prompter
      - response: teks jawaban dari assistant
    
    Tidak ada context/input karena oasst1 adalah percakapan langsung.
    """
    instruction = clean_text(sample.get("instruction", "") or "")
    response = clean_text(sample.get("response", "") or "")

    return {
        "instruction": instruction,
        "input": "",
        "output": response,
        "text": _build_text(SYSTEM_PROMPT_CHATBOT, instruction, "", response),
        "source": "openassistant"
    }


def format_coqa(sample: dict) -> dict:
    """
    CoQA struktur: satu sample = satu story + list questions + list answers.
    Formatter ini hanya bisa handle SATU Q&A pair per row,
    jadi loader harus sudah flatten dulu sebelum masuk sini.
    
    Kolom yang diexpect setelah flatten:
    - question: str  (satu pertanyaan)
    - answer: str    (satu jawaban)
    - context: str   (story/paragraph)
    """
    instruction = clean_text(sample.get("question", ""))
    context = clean_text(sample.get("context", "")[:500])  # story sebagai context
    
    # Ambil answer — sudah berupa string setelah di-flatten loader
    answer = sample.get("answer", "") or ""
    
    # Guard: kalau somehow masih list atau dict (flatten belum sempurna)
    if isinstance(answer, list):
        answer = answer[0] if answer else ""     # ambil elemen pertama
    if isinstance(answer, dict):
        answer = answer.get("input_text", "")   # ambil text dari dict

    response = clean_text(str(answer))

    return {
        "instruction": instruction,
        "input": context,
        "output": response,
        "text": _build_text(SYSTEM_PROMPT_QA, instruction, context, response),
        "source": "coqa"
    }


def format_company(sample: dict) -> dict:
    """
    Format company/enterprise dataset.
    Kolom: instruction, context, response — dari JSON/CSV/PDF/DOCX.
    
    PENTING: Menggunakan SYSTEM_PROMPT_COMPANY yang membatasi model
    hanya menggunakan informasi dari context. Ini mencegah model
    menambahkan fakta yang tidak ada (hallucination).
    """
    instruction = clean_text(sample.get("instruction", ""))
    context = clean_text(sample.get("context", "")[:500])
    response = clean_text(sample.get("response", ""))

    return {
        "instruction": instruction,
        "input": context,
        "output": response,
        "text": _build_text(SYSTEM_PROMPT_COMPANY, instruction, context, response),
        "source": "company"
    }


FORMATTERS = {
    "dolly": format_dolly,
    "alpaca": format_alpaca,
    "openassistant": format_openassistant,
    "coqa": format_coqa,
    "company": format_company,
}


def apply_formatter(dataset: Dataset, source: str) -> Dataset:
    formatter = FORMATTERS[source]
    
    # Hapus semua kolom asli DULU sebelum map, supaya tidak ada schema conflict
    # antara kolom lama (question, context, answer) dan kolom baru (instruction, input, output)
    formatted = dataset.map(
        formatter,
        remove_columns=dataset.column_names,  # ← hapus semua kolom lama saat map
        batched=False,
    )
        
    logger.info(f"Formatted {len(formatted)} samples from {source}")
    return formatted