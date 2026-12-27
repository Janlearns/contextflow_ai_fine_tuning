import os
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from app.utils.config import config
from app.utils.logger import logger


class StopOnEndToken(StoppingCriteria):
    """
    Custom stopping criteria: berhenti generate saat model output </s>.
    
    Masalah sebelumnya: model sering melanjutkan percakapan sendiri setelah jawaban selesai,
    karena tidak ada mekanisme stop yang tegas selain max_new_tokens.
    Dengan ini, model langsung berhenti setelah mengeluarkan end token.
    """
    def __init__(self, tokenizer):
        self.eos_token_id = tokenizer.eos_token_id
        # Juga tangkap </s> sebagai string token
        self.stop_token_ids = set()
        for token_str in ["</s>", "<|endoftext|>"]:
            token_ids = tokenizer.encode(token_str, add_special_tokens=False)
            self.stop_token_ids.update(token_ids)
        if self.eos_token_id:
            self.stop_token_ids.add(self.eos_token_id)
    
    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.shape[-1] == 0:
            return False
        last_token = input_ids[0, -1].item()
        return last_token in self.stop_token_ids


class ContextFlowPredictor:
    def __init__(self, model_dir: str = None, base_model: str = None):
        self.model_dir = model_dir or config.OUTPUT_MODEL_DIR
        self.base_model = base_model or config.BASE_MODEL
        self.model = None
        self.tokenizer = None
        self.is_finetuned = False
        self._load()

    def _load(self):
        """
        Load model: coba fine-tuned dulu, kalau tidak ada fallback ke base model.
        """
        finetuned_exists = os.path.exists(self.model_dir) and any(
            f.endswith(('.bin', '.safetensors', 'adapter_config.json'))
            for f in os.listdir(self.model_dir)
        ) if os.path.exists(self.model_dir) else False

        if finetuned_exists:
            logger.info(f"Loading fine-tuned model dari {self.model_dir}...")
            try:
                # pyrefly: ignore [missing-import]
                from peft import PeftModel
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
                base = AutoModelForCausalLM.from_pretrained(
                    self.base_model,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    trust_remote_code=True
                )
                if torch.cuda.is_available():
                    base = base.cuda()

                self.model = PeftModel.from_pretrained(base, self.model_dir)
                self.model.eval()
                self.is_finetuned = True
                logger.info("Fine-tuned model loaded successfully.")
                return
            except Exception as e:
                logger.warning(f"Gagal load fine-tuned model: {e}")

        # Fallback: gunakan base model langsung
        logger.info(f"Loading base model: {self.base_model}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            device_map={"": 0} if torch.cuda.is_available() else None,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
        )
        self.model.eval()
        self.is_finetuned = False
        logger.info("Base model loaded (belum fine-tuned).")

    def build_prompt(self, instruction: str, context: str = "", task_type: str = "auto") -> str:
        """
        Build prompt menggunakan formatter yang konsisten dengan training.
        
        task_type: "company", "chatbot", "qa", atau "auto" (deteksi otomatis).
        Prompt HARUS konsisten dengan format yang dipakai saat training di formatter.py.
        """
        from app.preprocessing.formatter import build_inference_prompt
        return build_inference_prompt(instruction, context, task_type)

    def predict(
        self,
        instruction: str,
        context: str = "",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        task_type: str = "auto",
    ) -> str:
        

        prompt = self.build_prompt(instruction, context, task_type)
        inputs = self.tokenizer(prompt, return_tensors="pt")

        # Pindahkan ke device yang sama dengan model
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Custom stopping criteria
        stop_criteria = StoppingCriteriaList([StopOnEndToken(self.tokenizer)])

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=top_p,
                repetition_penalty=1.2,      # Dinaikkan dari 1.1 → mengurangi repetisi
                pad_token_id=self.tokenizer.eos_token_id,
                stopping_criteria=stop_criteria,
            )

        decoded = self.tokenizer.decode(output[0], skip_special_tokens=False)
        
        # Extract response: ambil teks setelah <|assistant|>\n terakhir
        response = self._extract_response(decoded)
        
        return response

    def _extract_response(self, decoded: str) -> str:
        """
        Extract hanya bagian response dari output model.
        
        Lebih robust dari cara lama (decoded[len(prompt):]) karena:
        1. Cari marker <|assistant|> terakhir
        2. Potong di </s> pertama setelahnya
        3. Clean up token sisa
        """
        # Cari <|assistant|> terakhir
        marker = "<|assistant|>"
        idx = decoded.rfind(marker)
        
        if idx != -1:
            response = decoded[idx + len(marker):]
        else:
            # Fallback: ambil semuanya
            response = decoded
        
        # Potong di </s> pertama (akhir dari response)
        eos_idx = response.find("</s>")
        if eos_idx != -1:
            response = response[:eos_idx]
        
        # Bersihkan token-token khusus yang mungkin tersisa
        for token in ["<|system|>", "<|user|>", "<|assistant|>", "</s>", "<s>"]:
            response = response.replace(token, "")
        
        return response.strip()

    def get_status(self) -> str:
        if self.is_finetuned:
            return f"✅ Fine-tuned model: {self.model_dir}"
        else:
            return f"⚠️ Base model (belum fine-tuned): {self.base_model}"