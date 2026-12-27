import os
import pandas as pd
from datasets import Dataset, concatenate_datasets
from app.preprocessing.data_loader import load_all_datasets, save_raw_datasets
from app.preprocessing.formatter import apply_formatter
from app.preprocessing.cleaner import remove_duplicates, remove_missing, filter_by_length, filter_by_length_per_source
from app.utils.config import config
from app.utils.logger import logger
from typing import Tuple


def _balance_datasets(raw_datasets: dict, sample_size: int = None) -> dict:
    """
    Balancing dataset untuk mencegah chatbot data mendominasi company data.
    
    Masalah sebelumnya:
      - Dolly: ~15K, Alpaca: ~52K, OpenAssistant: ~12K, CoQA: ~100K
      - Company: hanya ~2-5K
      → Model lebih banyak belajar jadi chatbot daripada company profile generator.
    
    Solusi:
      1. Cap setiap source ke MAX_SAMPLES_PER_SOURCE (default: 5000)
      2. Duplikasi company data COMPANY_DATA_MULTIPLIER kali (default: 3x)
      → Proporsi company data meningkat signifikan
    """
    balanced = {}
    max_per_source = config.MAX_SAMPLES_PER_SOURCE
    
    for source, ds in raw_datasets.items():
        # Tentukan berapa banyak sample yang diambil
        if source == "company":
            # Company data: ambil semua, akan diduplikasi nanti
            n = min(len(ds), sample_size) if sample_size else len(ds)
        else:
            # Non-company: cap ke max_per_source
            n = min(len(ds), max_per_source)
            if sample_size:
                n = min(n, sample_size)
        
        balanced[source] = ds.select(range(n))
        logger.info(f"[Balance] {source}: {len(ds)} → {n} samples")
    
    # Duplikasi company data untuk memperkuat sinyal
    if "company" in balanced and config.COMPANY_DATA_MULTIPLIER > 1:
        company_ds = balanced["company"]
        multiplier = config.COMPANY_DATA_MULTIPLIER
        
        # Concatenate company data dengan dirinya sendiri
        copies = [company_ds] * multiplier
        balanced["company"] = concatenate_datasets(copies)
        
        logger.info(
            f"[Balance] Company data multiplied: "
            f"{len(company_ds)} × {multiplier} = {len(balanced['company'])} samples"
        )
    
    # Log proporsi final
    total = sum(len(ds) for ds in balanced.values())
    for source, ds in balanced.items():
        pct = len(ds) / total * 100
        logger.info(f"[Balance] Proportion: {source} = {len(ds)} ({pct:.1f}%)")
    
    return balanced


def run_preprocessing_pipeline(sample_size: int = None) -> Tuple[Dataset, Dataset]:
    """
    Pipeline preprocessing lengkap:
    1. Load semua dataset
    2. Balance dataset (cap chatbot, boost company)
    3. Format ke instruction style dengan task-specific system prompts
    4. Clean & deduplicate
    5. Shuffle dan split train/val
    6. Simpan ke disk
    """
    logger.info("=== Starting Preprocessing Pipeline ===")

    # Step 1: Load
    raw_datasets = load_all_datasets()
    save_raw_datasets(raw_datasets)

    # Step 2: Balance datasets — BARU
    raw_datasets = _balance_datasets(raw_datasets, sample_size)

    # Step 3: Format — sekarang dengan task-specific system prompts
    formatted = []
    for source, ds in raw_datasets.items():
        try:
            formatted_ds = apply_formatter(ds, source)
            formatted.append(formatted_ds)
        except Exception as e:
            logger.warning(f"Skipping {source} due to error: {e}")

    if not formatted:
        raise ValueError("Tidak ada dataset yang berhasil diformat!")

    combined = concatenate_datasets(formatted)
    logger.info(f"Total combined samples: {len(combined)}")

    # Step 4: Convert ke pandas untuk cleaning
    df = combined.to_pandas()

    # Clean
    df = remove_missing(df, required_cols=["instruction", "output"])
    df = remove_duplicates(df, subset=["instruction", "output"])
    df = filter_by_length_per_source(df, col="output")
    df = df[df["instruction"].str.len() >= 5]
    df = df.reset_index(drop=True)

    logger.info(f"Final clean samples: {len(df)}")

    # Log distribusi source setelah cleaning
    if "source" in df.columns:
        source_counts = df["source"].value_counts()
        logger.info(f"Source distribution after cleaning:\n{source_counts.to_string()}")

    # Step 5: Shuffle lalu split
    # Shuffle penting supaya model tidak belajar per-batch dari satu source saja
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    split_idx = int(len(df) * 0.9)
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]

    train_ds = Dataset.from_pandas(train_df, preserve_index=False)
    val_ds = Dataset.from_pandas(val_df, preserve_index=False)

    # Step 6: Simpan
    os.makedirs(config.FORMATTED_DATA_DIR, exist_ok=True)

    train_ds.save_to_disk(os.path.join(config.FORMATTED_DATA_DIR, "train"))
    val_ds.save_to_disk(os.path.join(config.FORMATTED_DATA_DIR, "val"))

    logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")
    logger.info("=== Preprocessing Pipeline Done ===")

    return train_ds, val_ds