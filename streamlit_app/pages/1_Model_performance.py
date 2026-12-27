import streamlit as st
import pandas as pd
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

st.set_page_config(page_title="Model Performance — ContextFlow", page_icon="◆", layout="wide")

# ═══════════════════════════════════════════════════════════════════════════
# HelloMonday-Inspired CSS — Dark Editorial + Glassmorphism + Animations
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
    /* ═══ Premium Fonts ═══ */
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600&display=swap');

    /* ═══ Global Theme ═══ */
    .stApp {
        background-color: #050505;
        font-family: 'Inter', sans-serif;
    }

    /* ═══ Hide Streamlit Chrome ═══ */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}

    /* ═══ Keyframe Animations ═══ */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }

    @keyframes slideInLeft {
        from {
            opacity: 0;
            transform: translateX(-40px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }

    @keyframes glowPulse {
        0%, 100% {
            box-shadow: 0 0 20px rgba(255, 107, 53, 0.0);
        }
        50% {
            box-shadow: 0 0 30px rgba(255, 107, 53, 0.08);
        }
    }

    @keyframes borderGlow {
        0%, 100% {
            border-color: rgba(255, 255, 255, 0.04);
        }
        50% {
            border-color: rgba(255, 107, 53, 0.15);
        }
    }

    @keyframes shimmer {
        0% { background-position: -200% center; }
        100% { background-position: 200% center; }
    }

    /* ═══ Page Header ═══ */
    .hm-page-header {
        animation: fadeInUp 0.8s cubic-bezier(0.16, 1, 0.3, 1) both;
        margin-bottom: 8px;
    }

    .hm-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 3.5rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.04em;
        line-height: 1.05;
        margin: 0;
        padding: 0;
    }

    .hm-title-accent {
        background: linear-gradient(135deg, #ff6b35, #f7c948);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    .hm-subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        font-weight: 400;
        color: #4a4a4a;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-top: 12px;
        margin-bottom: 40px;
        animation: fadeInUp 0.8s cubic-bezier(0.16, 1, 0.3, 1) 0.1s both;
    }

    /* ═══ Divider ═══ */
    .hm-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.06), transparent);
        margin: 48px 0;
        border: none;
        animation: fadeIn 1s ease 0.3s both;
    }

    /* ═══ Training Info Bar ═══ */
    .hm-info-bar {
        font-family: 'Inter', sans-serif;
        font-size: 0.78rem;
        color: #4a4a4a;
        padding: 14px 20px;
        background: rgba(255, 255, 255, 0.015);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 12px;
        margin-bottom: 32px;
        line-height: 1.8;
        animation: fadeInUp 0.8s cubic-bezier(0.16, 1, 0.3, 1) 0.15s both;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
    }

    .hm-info-bar strong {
        color: #888888;
        font-weight: 500;
    }

    /* ═══ Metric Cards Grid ═══ */
    .hm-metrics-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 14px;
        margin-bottom: 12px;
        animation: fadeInUp 0.8s cubic-bezier(0.16, 1, 0.3, 1) 0.2s both;
    }

    .hm-metric-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 16px;
        padding: 28px 20px;
        text-align: center;
        transition: all 0.5s cubic-bezier(0.16, 1, 0.3, 1);
        position: relative;
        overflow: hidden;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
    }

    .hm-metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(255, 107, 53, 0), transparent);
        transition: all 0.5s cubic-bezier(0.16, 1, 0.3, 1);
    }

    .hm-metric-card:hover {
        border-color: rgba(255, 107, 53, 0.25);
        background: rgba(255, 107, 53, 0.03);
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.3), 0 0 30px rgba(255, 107, 53, 0.05);
    }

    .hm-metric-card:hover::before {
        background: linear-gradient(90deg, transparent, rgba(255, 107, 53, 0.6), transparent);
    }

    .hm-metric-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.03em;
        line-height: 1;
        transition: all 0.5s cubic-bezier(0.16, 1, 0.3, 1);
    }

    .hm-metric-card:hover .hm-metric-value {
        background: linear-gradient(135deg, #ff6b35, #f7c948);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    .hm-metric-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.65rem;
        font-weight: 500;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #4a4a4a;
        margin-top: 10px;
        transition: color 0.5s ease;
    }

    .hm-metric-card:hover .hm-metric-label {
        color: #888888;
    }

    /* ═══ Evaluation Timestamp ═══ */
    .hm-eval-timestamp {
        font-family: 'Inter', sans-serif;
        font-size: 0.72rem;
        color: #3a3a3a;
        letter-spacing: 0.04em;
        margin-top: 4px;
        margin-bottom: 0;
        animation: fadeIn 1s ease 0.4s both;
    }

    .hm-eval-timestamp span {
        color: #555555;
    }

    /* ═══ Section Titles ═══ */
    .hm-section-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.3rem;
        font-weight: 600;
        color: #ffffff;
        letter-spacing: -0.02em;
        margin-bottom: 20px;
        padding-left: 14px;
        border-left: 2px solid #ff6b35;
        animation: slideInLeft 0.6s cubic-bezier(0.16, 1, 0.3, 1) both;
    }

    /* ═══ Empty State ═══ */
    .hm-empty-state {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-height: 50vh;
        animation: fadeInUp 1s cubic-bezier(0.16, 1, 0.3, 1) both;
    }

    .hm-empty-icon {
        font-size: 4rem;
        margin-bottom: 24px;
        opacity: 0.3;
        animation: glowPulse 3s ease-in-out infinite;
    }

    .hm-empty-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.8rem;
        font-weight: 600;
        color: #ffffff;
        letter-spacing: -0.02em;
        margin-bottom: 12px;
        text-align: center;
    }

    .hm-empty-desc {
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        font-weight: 300;
        color: #4a4a4a;
        text-align: center;
        max-width: 500px;
        line-height: 1.7;
        margin-bottom: 32px;
    }

    .hm-empty-cmd {
        font-family: 'JetBrains Mono', 'Fira Code', monospace;
        font-size: 0.8rem;
        color: #ff6b35;
        background: rgba(255, 107, 53, 0.06);
        border: 1px solid rgba(255, 107, 53, 0.15);
        border-radius: 10px;
        padding: 14px 28px;
        letter-spacing: 0.02em;
        animation: borderGlow 3s ease-in-out infinite;
    }

    /* ═══ Data Table Styling ═══ */
    .stDataFrame {
        animation: fadeInUp 0.6s cubic-bezier(0.16, 1, 0.3, 1) both;
    }

    .stDataFrame [data-testid="stDataFrameResizable"] {
        border: 1px solid rgba(255, 255, 255, 0.04) !important;
        border-radius: 12px !important;
        overflow: hidden;
    }

    /* ═══ Scrollbar ═══ */
    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb {
        background: rgba(255, 255, 255, 0.06);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(255, 255, 255, 0.12);
    }

    /* ═══ Spinner ═══ */
    .stSpinner > div {
        border-top-color: #ff6b35 !important;
    }

    /* ═══ Warning/Info boxes ═══ */
    .stAlert {
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.04) !important;
        font-family: 'Inter', sans-serif !important;
        animation: fadeInUp 0.6s cubic-bezier(0.16, 1, 0.3, 1) both;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# Data Loading (Logic Preserved 100%)
# ═══════════════════════════════════════════════════════════════════════════
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "models", "contextflow-finetuned", "checkpoint-5400")
TRAINER_STATE_PATH = os.path.join(CHECKPOINT_DIR, "trainer_state.json")

# Load evaluation results dari file JSON (disimpan oleh evaluation.ipynb)
EVAL_RESULTS_PATH = os.path.join(PROJECT_ROOT, "models", "contextflow-finetuned", "evaluation_results.json")

eval_data = None
EVAL_METRICS = None
PERPLEXITY = None
EVALUATED_AT = None

if os.path.exists(EVAL_RESULTS_PATH):
    with open(EVAL_RESULTS_PATH, "r") as f:
        eval_data = json.load(f)
    EVAL_METRICS = eval_data.get("eval_metrics", None)
    PERPLEXITY = eval_data.get("perplexity", None)
    EVALUATED_AT = eval_data.get("evaluated_at", None)

# Load trainer_state.json untuk training curve
train_steps = []
train_losses = []
eval_steps = []
eval_losses = []

if os.path.exists(TRAINER_STATE_PATH):
    with open(TRAINER_STATE_PATH, "r") as f:
        trainer_state = json.load(f)

    for log in trainer_state.get("log_history", []):
        if "loss" in log and "eval_loss" not in log:
            train_steps.append(log["step"])
            train_losses.append(log["loss"])
        elif "eval_loss" in log:
            eval_steps.append(log["step"])
            eval_losses.append(log["eval_loss"])

    best_metric = trainer_state.get("best_metric")
    best_checkpoint = trainer_state.get("best_model_checkpoint", "")
    global_step = trainer_state.get("global_step", 0)
else:
    best_metric = None
    best_checkpoint = ""
    global_step = 0

final_train_loss = train_losses[-1] if train_losses else "N/A"
final_eval_loss = eval_losses[-1] if eval_losses else "N/A"

# ═══════════════════════════════════════════════════════════════════════════
# Page Header (Always Visible)
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hm-page-header">
    <h1 class="hm-title">Model <span class="hm-title-accent">Performance</span></h1>
</div>
""", unsafe_allow_html=True)
st.markdown('<p class="hm-subtitle">Fine-tuning evaluation results</p>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# Empty State — Jika JSON evaluasi tidak ada, kosongkan halaman
# ═══════════════════════════════════════════════════════════════════════════
if EVAL_METRICS is None:
    st.markdown("""
    <div class="hm-empty-state">
        <div class="hm-empty-icon">◇</div>
        <div class="hm-empty-title">Model Belum Di-Evaluasi</div>
        <div class="hm-empty-desc">
            Hasil evaluasi model fine-tuning belum tersedia.
            Jalankan notebook evaluasi / lakukan fine-tuning terlebih dahulu untuk melihat
            metrik performa model di halaman ini.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ═══════════════════════════════════════════════════════════════════════════
# Content — Hanya render jika data evaluasi ada
# ═══════════════════════════════════════════════════════════════════════════

# ─── Training Info Bar ───
_best_metric_str = f"{best_metric:.4f}" if best_metric else "N/A"
st.markdown(f"""
<div class="hm-info-bar">
    <strong>Base Model</strong>&nbsp; TinyLlama/TinyLlama-1.1B-Chat-v1.0 &nbsp;&nbsp;·&nbsp;&nbsp;
    <strong>Method</strong>&nbsp; LoRA (r=32, α=64) &nbsp;&nbsp;·&nbsp;&nbsp;
    <strong>Steps</strong>&nbsp; {global_step:,} &nbsp;&nbsp;·&nbsp;&nbsp;
    <strong>Best Checkpoint</strong>&nbsp; eval_loss: {_best_metric_str}
</div>
""", unsafe_allow_html=True)

# ─── Metrics Cards ───
_perplexity_str = f"{PERPLEXITY:.2f}" if PERPLEXITY else "N/A"
_evaluated_at_str = EVALUATED_AT if EVALUATED_AT else "N/A"

st.markdown(f"""
<div class="hm-metrics-grid">
    <div class="hm-metric-card">
        <div class="hm-metric-value">{EVAL_METRICS.get('bleu', 'N/A')}</div>
        <div class="hm-metric-label">BLEU Score</div>
    </div>
    <div class="hm-metric-card">
        <div class="hm-metric-value">{EVAL_METRICS.get('rouge1', 'N/A')}</div>
        <div class="hm-metric-label">ROUGE-1</div>
    </div>
    <div class="hm-metric-card">
        <div class="hm-metric-value">{EVAL_METRICS.get('rouge2', 'N/A')}</div>
        <div class="hm-metric-label">ROUGE-2</div>
    </div>
    <div class="hm-metric-card">
        <div class="hm-metric-value">{EVAL_METRICS.get('rougeL', 'N/A')}</div>
        <div class="hm-metric-label">ROUGE-L</div>
    </div>
    <div class="hm-metric-card">
        <div class="hm-metric-value">{_perplexity_str}</div>
        <div class="hm-metric-label">Perplexity</div>
    </div>
    <div class="hm-metric-card">
        <div class="hm-metric-value">{final_train_loss if isinstance(final_train_loss, str) else f'{final_train_loss:.4f}'}</div>
        <div class="hm-metric-label">Final Train Loss</div>
    </div>
</div>
<p class="hm-eval-timestamp">📅 <span>Evaluasi terakhir:</span> {_evaluated_at_str}</p>
""", unsafe_allow_html=True)

st.markdown('<div class="hm-divider"></div>', unsafe_allow_html=True)

# ─── Training & Validation Loss Chart ───
col1, col2 = st.columns(2)

with col1:
    st.markdown('<p class="hm-section-title">Training vs Validation Loss</p>', unsafe_allow_html=True)

    if train_steps and eval_steps:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        fig.patch.set_facecolor('#050505')
        ax.set_facecolor('#0a0a0a')

        # Subsample train loss for smoother plot (every 5th point)
        sub_steps = train_steps[::5]
        sub_losses = train_losses[::5]

        ax.plot(sub_steps, sub_losses, label="Train Loss", color="#ff6b35", linewidth=1.5, alpha=0.8)
        ax.plot(eval_steps, eval_losses, label="Eval Loss", color="#555555", linewidth=2, alpha=0.9, marker='o', markersize=3)

        # Mark best checkpoint
        if best_metric:
            best_step_idx = eval_losses.index(min(eval_losses))
            ax.axvline(x=eval_steps[best_step_idx], color="#f7c948", linestyle="--", linewidth=0.8, alpha=0.4, label=f"Best (step {eval_steps[best_step_idx]})")
            ax.plot(eval_steps[best_step_idx], min(eval_losses), 'o', color="#f7c948", markersize=8, zorder=5)

        ax.set_xlabel("Steps", color="#3a3a3a", fontsize=9, fontfamily='Inter')
        ax.set_ylabel("Loss", color="#3a3a3a", fontsize=9, fontfamily='Inter')
        ax.legend(facecolor="#0a0a0a", edgecolor="#1a1a1a", labelcolor="#666666", fontsize=7)
        ax.tick_params(colors="#2a2a2a", labelsize=8)
        ax.grid(True, alpha=0.03, color="#ffffff")
        for spine in ax.spines.values():
            spine.set_color("#1a1a1a")
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.warning("Training data not found. Run `python train.py` first.")

with col2:
    st.markdown('<p class="hm-section-title">Evaluation Metrics Detail</p>', unsafe_allow_html=True)
    _num_samples = EVAL_METRICS.get("num_samples", "N/A")
    _sample_note = f"{_num_samples} sample eval"
    metrics_df = pd.DataFrame({
        "Metric": ["BLEU Score", "ROUGE-1", "ROUGE-2", "ROUGE-L", "Perplexity",
                    "Train Loss (final)", "Eval Loss (final)", "Best Eval Loss"],
        "Value": [
            EVAL_METRICS.get("bleu", "N/A"),
            EVAL_METRICS.get("rouge1", "N/A"),
            EVAL_METRICS.get("rouge2", "N/A"),
            EVAL_METRICS.get("rougeL", "N/A"),
            round(PERPLEXITY, 4) if PERPLEXITY else "N/A",
            round(final_train_loss, 4) if isinstance(final_train_loss, float) else final_train_loss,
            round(final_eval_loss, 4) if isinstance(final_eval_loss, float) else final_eval_loss,
            round(best_metric, 4) if best_metric else "N/A",
        ],
        "Note": [
            _sample_note,
            _sample_note,
            _sample_note,
            _sample_note,
            _sample_note,
            f"Step {global_step}",
            f"Step {global_step}",
            "Best checkpoint",
        ],
    })
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

st.markdown('<div class="hm-divider"></div>', unsafe_allow_html=True)

# ─── Eval Loss Progression ───
st.markdown('<p class="hm-section-title">Evaluation Loss Over Training</p>', unsafe_allow_html=True)

if eval_steps:
    fig2, ax2 = plt.subplots(figsize=(14, 4))
    fig2.patch.set_facecolor('#050505')
    ax2.set_facecolor('#0a0a0a')

    ax2.plot(eval_steps, eval_losses, color="#ff6b35", linewidth=2, marker='o', markersize=4, alpha=0.9)
    ax2.fill_between(eval_steps, eval_losses, min(eval_losses), alpha=0.03, color="#ff6b35")

    # Annotate best
    min_idx = eval_losses.index(min(eval_losses))
    ax2.annotate(f"Best: {min(eval_losses):.4f}",
                 xy=(eval_steps[min_idx], eval_losses[min_idx]),
                 xytext=(eval_steps[min_idx] + 300, eval_losses[min_idx] - 0.15),
                 color="#f7c948", fontsize=8,
                 arrowprops=dict(arrowstyle='->', color='#f7c948', lw=0.8))

    ax2.set_xlabel("Steps", color="#3a3a3a", fontsize=9, fontfamily='Inter')
    ax2.set_ylabel("Eval Loss", color="#3a3a3a", fontsize=9, fontfamily='Inter')
    ax2.tick_params(colors="#2a2a2a", labelsize=8)
    ax2.grid(True, alpha=0.03, color="#ffffff")
    for spine in ax2.spines.values():
        spine.set_color("#1a1a1a")
    plt.tight_layout()
    st.pyplot(fig2)
else:
    st.warning("No evaluation data available.")

st.markdown('<div class="hm-divider"></div>', unsafe_allow_html=True)

# ─── Training Configuration ───
st.markdown('<p class="hm-section-title">Training Configuration</p>', unsafe_allow_html=True)
config_df = pd.DataFrame({
    "Parameter": ["Base Model", "LoRA Rank (r)", "LoRA Alpha", "LoRA Dropout", "Target Modules",
                   "Batch Size", "Gradient Accumulation", "Learning Rate", "LR Scheduler",
                   "Warmup Ratio", "Epochs", "Max Seq Length", "Total Steps", "Best Checkpoint",
                   "Data Balancing", "System Prompts"],
    "Value": ["TinyLlama-1.1B-Chat-v1.0", "32", "64", "0.05",
              "q/k/v/o_proj + gate/up/down_proj",
              "1", "16", "2e-5", "cosine",
              "0.1", "4", "512", str(global_step), f"Best loss: {_best_metric_str}",
              "Max 5K/source, Company 3x", "Task-specific (company/chatbot/qa)"],
})
st.dataframe(config_df, use_container_width=True, hide_index=True)