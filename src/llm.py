"""Chat LLM backends: a local Hugging Face model (fp16 or 4-bit, optional LoRA adapter) with batched generation,
and a scripted fake for tests."""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def _dtype_kw(torch_dtype):
    import transformers
    from packaging.version import Version
    return {"dtype": torch_dtype} if Version(transformers.__version__) >= Version("4.56") else {"torch_dtype": torch_dtype}


class HFChat:
    def __init__(self, model_id, adapter=None, load_4bit=False, device=None, batch=8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.batch = batch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dt = torch.float16 if torch.cuda.is_available() else torch.float32
        kw = dict(_dtype_kw(dt))
        if load_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
            kw["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        if "device_map" not in kw:
            self.model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.name = model_id + (" + LoRA" if adapter else "") + (" (4-bit)" if load_4bit else "")

    def prompt(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, batch_messages, max_new_tokens=256):
        import torch
        outs = []
        dev = next(self.model.parameters()).device
        for i in range(0, len(batch_messages), self.batch):
            texts = [self.prompt(m) for m in batch_messages[i:i + self.batch]]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            outs += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs

    def close(self):
        import gc

        import torch
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class FakeLLM:
    """Deterministic stand-in for tests: answers with `fn(ocr_text)` (e.g. the rule parser as JSON)."""

    def __init__(self, fn, name="fake"):
        self.fn, self.name = fn, name

    def generate(self, batch_messages, max_new_tokens=256):
        out = []
        for msgs in batch_messages:
            u = msgs[-1]["content"]
            txt = u.split("<<<\n", 1)[-1].rsplit("\n>>>", 1)[0]
            out.append(self.fn(txt))
        return out

    def close(self):
        pass


class OpenAIChat:
    """Any OpenAI-compatible chat endpoint (OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL)."""

    def __init__(self, model=None, base_url=None, api_key=None):
        import os

        from openai import OpenAI
        self.client = OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
                             api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.name = self.model

    def generate(self, batch_messages, max_new_tokens=256):
        out = []
        for m in batch_messages:
            r = self.client.chat.completions.create(model=self.model, messages=m, max_tokens=max_new_tokens,
                                                    temperature=0)
            out.append(r.choices[0].message.content or "")
        return out

    def close(self):
        pass
