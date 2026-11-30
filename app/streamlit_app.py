"""Streamlit: speak (or upload) a Bangla question -> Whisper (fine-tuned) -> LLM -> MMS-TTS answer.

    MODEL_ID=your-hf-user/whisper-small-bn-openslr53 streamlit run app/streamlit_app.py
    LLM: OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL for any OpenAI-compatible endpoint, else LLM_MODEL locally
"""
import io
import os
import sys
from pathlib import Path

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(p))

import numpy as np
import soundfile as sf
import streamlit as st
import torch

from src.asr import WhisperASR, load
from src.assistant import VoiceAssistant

MODEL_ID = os.environ.get("MODEL_ID", "openai/whisper-small")
LLM_MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
st.set_page_config(page_title="বাংলা ভয়েস অ্যাসিস্ট্যান্ট", page_icon="🎙️", layout="centered")


@st.cache_resource
def assistant():
    m, p = load(MODEL_ID, DEV)
    if os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_KEY"):
        from src.llm import OpenAIChat
        llm = OpenAIChat()
    else:
        from src.llm import HFChat
        llm = HFChat(LLM_MODEL, batch=1)
    from src.tts import MMSTTS
    return VoiceAssistant(WhisperASR(m, p, DEV, "bn", 1), llm, MMSTTS(device=DEV), 160)


st.title("🎙️ বাংলা ভয়েস অ্যাসিস্ট্যান্ট")
st.caption("বাংলায় প্রশ্ন করুন — Whisper (OpenSLR 53-এ ফাইন-টিউন করা) শুনবে, LLM উত্তর দেবে, MMS-TTS বলে শোনাবে।")
rec = st.audio_input("মাইকে প্রশ্ন বলুন") if hasattr(st, "audio_input") else None
up = st.file_uploader("অথবা অডিও ফাইল দিন (wav / flac / ogg)", type=["wav", "flac", "ogg", "mp3"])
src = rec or up
if src is None:
    st.stop()
a, sr = sf.read(io.BytesIO(src.getvalue()), dtype="float32", always_2d=False)
a = a.mean(1) if a.ndim > 1 else a
with st.spinner("শুনছি, ভাবছি, বলছি…"):
    r = assistant().respond(np.asarray(a, np.float32), sr)
st.markdown(f"**আপনি বললেন:** {r['question']}")
st.markdown(f"**উত্তর:** {r['answer']}")
buf = io.BytesIO()
sf.write(buf, r["audio"], r["sr"], format="WAV")
st.audio(buf.getvalue(), format="audio/wav", autoplay=True)
st.caption(f"সময়: ASR {r['asr_s']:.1f}s · LLM {r['llm_s']:.1f}s · TTS {r['tts_s']:.1f}s")
