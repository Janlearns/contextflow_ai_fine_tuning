import os
from pathlib import Path
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv

# Load .env dari root project
_project_root = Path(__file__).resolve().parent.parent.parent
load_dotenv(_project_root / ".env")


class Config:
    # Supabase
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_KEY: str = os.getenv("SUPABASE_KEY", "")
    SUPABASE_SERVICE_KEY: str = os.getenv("SUPABASE_SERVICE_KEY", "")
    SUPABASE_DB_URL: str = os.getenv("SUPABASE_DB_URL", "")

    # Model
    BASE_MODEL: str = os.getenv("BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    OUTPUT_MODEL_DIR: str = str(
        _project_root / os.getenv("OUTPUT_MODEL_DIR", "models/contextflow-finetuned")
    ) if not os.path.isabs(os.getenv("OUTPUT_MODEL_DIR", "")) else os.getenv("OUTPUT_MODEL_DIR")

    # Training — Parameter yang sudah di-tuning untuk output quality
    # ─────────────────────────────────────────────────────────────────
    # LR 2e-5: diturunkan dari 2e-4 → lebih stabil, model belajar pola format
    #          tanpa overshoot (LR tinggi bikin model "lupa" format target)
    LEARNING_RATE: float = float(os.getenv("LEARNING_RATE", "2e-5"))
    
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "1"))
    
    # Epochs 4: lebih banyak pass supaya model benar-benar menginternalisasi
    # perbedaan system prompt antara company vs chatbot
    NUM_EPOCHS: int = int(os.getenv("NUM_EPOCHS", "4"))
    
    # Max seq length 512: dinaikkan dari 256.
    # 256 terlalu pendek — company context sering terpotong, model kehilangan info.
    # Dengan 512, context + response bisa masuk utuh → model belajar mapping lebih baik.
    MAX_SEQ_LENGTH: int = int(os.getenv("MAX_SEQ_LENGTH", "512"))

    # ─── Data Balancing ───
    # Max samples per source dataset untuk mencegah chatbot data mendominasi.
    # Tanpa ini, ~50K dolly + 50K alpaca overwhelm ~5K company data.
    MAX_SAMPLES_PER_SOURCE: int = int(os.getenv("MAX_SAMPLES_PER_SOURCE", "5000"))
    
    # Company data multiplier — duplikasi data company untuk memperkuat sinyal.
    # Company data biasanya jauh lebih sedikit dari public datasets.
    COMPANY_DATA_MULTIPLIER: int = int(os.getenv("COMPANY_DATA_MULTIPLIER", "3"))

    # Paths (relative to project root)
    PROJECT_ROOT: str = str(_project_root)
    RAW_DATA_DIR: str = str(_project_root / "data" / "raw")
    PROCESSED_DATA_DIR: str = str(_project_root / "data" / "processed")
    FORMATTED_DATA_DIR: str = str(_project_root / "data" / "formatted")
    MODELS_DIR: str = str(_project_root / "models")
    LOGS_DIR: str = str(_project_root / "logs")


config = Config()

# Buat direktori yang diperlukan
os.makedirs(config.RAW_DATA_DIR, exist_ok=True)
os.makedirs(config.PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(config.FORMATTED_DATA_DIR, exist_ok=True)
os.makedirs(config.MODELS_DIR, exist_ok=True)
os.makedirs(config.LOGS_DIR, exist_ok=True)