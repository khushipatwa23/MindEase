"""Optional Falcon-7B-Instruct + LoRA fallback for messages the dataset doesn't cover.

The model is loaded lazily on the first message that needs it, so the UI opens immediately.
It requires an NVIDIA GPU (4-bit bitsandbytes). Without one, MindEase keeps working on
retrieval alone.
"""

from __future__ import annotations

import logging
import threading

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are MindEase, a supportive mental health assistant. "
    "Respond with empathy and kindness in 2-4 sentences. "
    "Do not diagnose the user and do not claim to be a medical professional.\n\n"
)


class FalconResponder:
    def __init__(self, settings):
        self.settings = settings
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()
        self.available = self._check()

    def _check(self) -> bool:
        try:
            import torch  # noqa: F401
            import peft  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            log.warning("LLM requested but torch/transformers/peft are missing. Install requirements-llm.txt.")
            return False
        import torch

        if not torch.cuda.is_available():
            log.warning("LLM requested but no CUDA GPU was found. Running in retrieval-only mode.")
            return False
        if not (self.settings.adapter_path / "adapter_model.safetensors").is_file():
            log.warning("LoRA adapter not found at %s.", self.settings.adapter_path)
            return False
        return True

    def _load(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        log.info("Loading %s in 4-bit (first time downloads ~14 GB)...", self.settings.base_model)
        tok = AutoTokenizer.from_pretrained(self.settings.base_model)
        tok.pad_token = tok.pad_token or tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            self.settings.base_model,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            ),
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        model = PeftModel.from_pretrained(base, str(self.settings.adapter_path))
        model.eval()
        self._model, self._tokenizer = model, tok
        log.info("Falcon + LoRA adapter ready.")

    def generate(self, user_input: str) -> str | None:
        if not self.available:
            return None
        import torch

        with self._lock:
            if self._model is None:
                self._load()
            prompt = f"{SYSTEM_PROMPT}User: {user_input}\nBot:"
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            try:
                with torch.inference_mode():
                    out = self._model.generate(
                        **inputs,
                        max_new_tokens=self.settings.max_new_tokens,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                        repetition_penalty=1.15,
                        pad_token_id=self._tokenizer.eos_token_id,
                    )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                return None
        text = self._tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        # The model sometimes continues the dialogue on its own; keep only its first turn.
        text = text.split("\nUser:")[0].split("\nBot:")[0].strip()
        return text or None
