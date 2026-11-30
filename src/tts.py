"""Text-to-speech: Meta MMS-TTS Bengali (VITS). Long answers are spoken sentence by sentence; a fixed seed makes the
stochastic duration predictor reproducible. FakeTTS is a tone generator for tests."""
from __future__ import annotations

import re

import numpy as np
import torch


class MMSTTS:
    def __init__(self, model_id="facebook/mms-tts-ben", device="cpu", seed=0):
        from transformers import AutoTokenizer, VitsModel
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.m = VitsModel.from_pretrained(model_id).to(device).eval()
        self.dev, self.seed = device, seed
        self.sr = self.m.config.sampling_rate
        self.uroman = None
        if getattr(self.tok, "is_uroman", False):                 # some MMS languages need romanised input
            import uroman as ur
            self.uroman = ur.Uroman()

    @torch.no_grad()
    def __call__(self, text: str) -> tuple[np.ndarray, int]:
        parts = [p.strip() for p in re.split(r"(?<=[।?!.])\s+", text or "") if p.strip()]
        out = []
        for p in parts:
            t = self.uroman.romanize_string(p) if self.uroman else p
            enc = self.tok(t, return_tensors="pt")
            if enc["input_ids"].shape[1] < 2:
                continue
            torch.manual_seed(self.seed)
            w = self.m(**{k: v.to(self.dev) for k, v in enc.items()}).waveform[0].float().cpu().numpy()
            out += [w, np.zeros(int(0.25 * self.sr), np.float32)]
        return (np.concatenate(out) if out else np.zeros(self.sr // 2, np.float32)), self.sr


class FakeTTS:
    sr = 16_000

    def __call__(self, text):
        n = max(1, len(text or "")) * 400
        t = np.arange(n) / self.sr
        return (0.1 * np.sin(2 * np.pi * (200 + 5 * (len(text or "") % 50)) * t)).astype(np.float32), self.sr


def resample(a: np.ndarray, sr: int, to: int = 16_000) -> np.ndarray:
    if sr == to:
        return a
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(sr, to)
    return resample_poly(a, to // g, sr // g).astype(np.float32)
