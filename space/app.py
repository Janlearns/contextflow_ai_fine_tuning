from pathlib import Path
from threading import Thread

import spaces  # must be imported before torch on ZeroGPU
import gradio as gr
import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER = str(Path(__file__).parent / "adapter")
MAX_PROMPT_CHARS = 4000

config = PeftConfig.from_pretrained(ADAPTER)
config.lora_alpha = 32  # trained with 64, but at full strength the model rarely ends an answer
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16)
# ZeroGPU has no real GPU at startup, but PEFT would pick "cuda" and crash.
model = PeftModel.from_pretrained(model, ADAPTER, config=config, torch_device="cpu").merge_and_unload().eval()
model.to("cuda" if torch.cuda.is_available() else "cpu")


@spaces.GPU(duration=20)
def generate(prompt: str):
    """Continue a prompt built by docs/prompt.js, yielding the answer so far."""
    if not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
        raise gr.Error(f"The prompt must have 1 to {MAX_PROMPT_CHARS} characters.")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=60)
    Thread(
        target=model.generate,
        kwargs=dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=200,
            do_sample=False,
            repetition_penalty=1.1,
            # Training padded with </s>, so the model rarely ends an answer unless nudged.
            sequence_bias=[[[tokenizer.eos_token_id], 2.0]],
            stop_strings=["<|user|>", "<|system|>"],
            tokenizer=tokenizer,
        ),
        daemon=True,
    ).start()
    reply = ""
    for text in streamer:
        reply += text
        yield reply.split("<|")[0].strip()


demo = gr.Interface(generate, gr.Textbox(label="Prompt", lines=8), gr.Textbox(label="Answer"), api_name="chat", title="ContextFlow AI")

if __name__ == "__main__":
    demo.launch()
