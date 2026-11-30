from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    seed: int = 42

    # --- ASR data: OpenSLR 53, Large Bengali ASR training set (~196 k utterances, ~229 h, CC BY-SA 4.0) ---
    local_dirs: list = field(default_factory=lambda: ["/kaggle/input"])    # any folder with utt_spk_text.tsv (+ audio or zips)
    audio_dir: str = "/tmp/slr53"                                           # download / extraction target (~15 GB)
    download: bool = True
    mirrors: tuple = ("https://openslr.trmal.net/resources/53/", "https://openslr.elda.org/resources/53/",
                      "https://www.openslr.org/resources/53/")
    zips: tuple = tuple(f"asr_bengali_{c}.zip" for c in "0123456789abcdef")
    download_workers: int = 4
    val_pct: int = 2                                    # speaker-disjoint split: 2 % of speakers val, 2 % test
    test_pct: int = 2
    max_audio_s: float = 30.0
    test_max: int = 3000                                # test utterances scored per model (0 = all)
    val_max: int = 400                                  # validation utterances for the periodic WER check

    # --- Whisper fine-tuning (full fine-tune, fp16 autocast, resumable) ---
    asr_model: str = "openai/whisper-small"
    asr_baselines: tuple = ("openai/whisper-small", "openai/whisper-large-v3-turbo")   # zero-shot references
    language: str = "bengali"
    max_steps: int = 6200                               # ~1 epoch over all training utterances at 32 / step
    batch_size: int = 16
    grad_accum: int = 2
    lr: float = 1e-5
    warmup: int = 500
    num_workers: int = 4
    grad_ckpt: bool = False                             # off = ~30 % faster; switched on automatically after a CUDA OOM
    freeze_encoder: bool = False                        # True = train the decoder only: ~2x faster, somewhat higher WER
    log_every: int = 50                                 # progress line (s / step, ETA) every 50 steps
    eval_every: int = 1000
    ckpt_every: int = 500
    stop_after_steps: int = 0                           # >0: pause after this many steps in this session (resume later)
    eval_batch: int = 32

    # --- assistant: LLM + TTS ---
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"         # answers in Bangla
    llm_4bit: bool = True
    tts_model: str = "facebook/mms-tts-ben"             # VITS, CC BY-NC 4.0 (non-commercial)
    max_answer_tokens: int = 160

    # --- outputs ---
    work_dir: str = "/kaggle/working/voice"
    hub_model_repo: str = ""                # e.g. "your-hf-user/whisper-small-bn-openslr53" (needs HF_TOKEN)
    hub_space_repo: str = ""                # e.g. "your-hf-user/bangla-voice-assistant"   (Streamlit Space)
    hf_token_secret: str = "HF_TOKEN"

    # --- checkpoints in your GCS bucket -> resume after a crash ---
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "voice-assistant"
    run_name: str = "main"
    local_store: str = ""

    def to_dict(self):
        return asdict(self)
