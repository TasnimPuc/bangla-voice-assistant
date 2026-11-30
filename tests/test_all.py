"""Offline tests: a fake OpenSLR 53 layout (tsv + flac, and zipped for the download path), a tiny random Whisper with a
real Whisper tokenizer layout, scripted LLM and tone TTS. Checks data discovery + speaker split, normalisation,
download/extract/resume, exact training resume, keyword scoring and the full pipeline / notebook."""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config

TEXTS = ["আমি ভালো আছি", "বাংলাদেশের রাজধানী ঢাকা", "আজ আবহাওয়া খুব সুন্দর।", "তুমি কোথায় যাচ্ছ?", "এক দুই তিন চার"]


def _cfg(tmp, **kw):
    base = dict(work_dir=str(tmp / "o"), local_dirs=[str(tmp / "slr")], audio_dir=str(tmp / "dl"), download=False,
                val_pct=10, test_pct=10, test_max=12, val_max=6, max_steps=6, batch_size=2, grad_accum=2, warmup=2,
                num_workers=0, eval_every=3, ckpt_every=2, eval_batch=4, max_answer_tokens=8, local_store=str(tmp / "bucket"))
    base.update(kw)
    return Config(**base)


def write_slr(root: Path, n_spk=30, per=4, seed=0):
    import soundfile as sf
    r = np.random.default_rng(seed)
    rows = []
    for s in range(n_spk):
        for k in range(per):
            uid = f"{r.integers(16**8):08x}"
            d = root / "asr_bengali" / "data" / uid[:2]
            d.mkdir(parents=True, exist_ok=True)
            sf.write(d / f"{uid}.flac", (0.05 * r.standard_normal(16000)).astype(np.float32), 16000)
            rows.append(f"{uid}\tspk{s:03d}\t{TEXTS[(s + k) % len(TEXTS)]}")
    (root / "asr_bengali").mkdir(parents=True, exist_ok=True)
    (root / "asr_bengali" / "utt_spk_text.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")


@pytest.fixture(scope="session")
def tiny_whisper(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import (GenerationConfig, WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration,
                              WhisperProcessor, WhisperTokenizer)
    from transformers.models.whisper.tokenization_whisper import LANGUAGES
    d = tmp_path_factory.mktemp("tw")
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(TEXTS * 20, trainers.BpeTrainer(vocab_size=400, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                           special_tokens=["<|endoftext|>"]))
    m = json.loads(tk.to_str())["model"]
    (d / "vocab.json").write_text(json.dumps(m["vocab"], ensure_ascii=False), encoding="utf-8")
    (d / "merges.txt").write_text("#version: 0.2\n" + "\n".join(" ".join(x) if isinstance(x, list) else x for x in m["merges"]), encoding="utf-8")
    langs = [f"<|{c}|>" for c in LANGUAGES]
    tok = WhisperTokenizer(str(d / "vocab.json"), str(d / "merges.txt"), unk_token="<|endoftext|>", bos_token="<|endoftext|>",
                           eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    tok.add_special_tokens({"additional_special_tokens": ["<|startoftranscript|>"] + langs + [
        "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nocaptions|>", "<|notimestamps|>"]})
    sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
    cfg = WhisperConfig(vocab_size=len(tok), d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                        decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=80, max_source_positions=1500,
                        max_target_positions=448, decoder_start_token_id=sot, pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id, bos_token_id=tok.eos_token_id)
    model = WhisperForConditionalGeneration(cfg)
    model.generation_config = GenerationConfig(
        decoder_start_token_id=sot, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, max_length=64,
        lang_to_id={t: tok.convert_tokens_to_ids(t) for t in langs}, is_multilingual=True,
        task_to_id={"transcribe": tok.convert_tokens_to_ids("<|transcribe|>"), "translate": tok.convert_tokens_to_ids("<|translate|>")},
        no_timestamps_token_id=tok.convert_tokens_to_ids("<|notimestamps|>"))
    model.save_pretrained(d)
    WhisperProcessor(WhisperFeatureExtractor(feature_size=80), tok).save_pretrained(d)
    return str(d)


@pytest.fixture
def slr(tmp_path):
    write_slr(tmp_path / "slr")
    return tmp_path


def test_data_and_split(slr):
    from src import asr_data
    cfg = _cfg(slr)
    df = asr_data.split(asr_data.locate(cfg), cfg)
    assert len(df) == 120 and df.path.map(lambda p: Path(p).exists()).all()
    spk = df.groupby("split").speaker.apply(set)
    assert not (spk["train"] & spk["test"]) and not (spk["train"] & spk.get("val", set()))
    assert asr_data.norm_text("আজ আবহাওয়া খুব সুন্দর।  ") == "আজ আবহাওয়া খুব সুন্দর"
    assert asr_data.load_audio(df.path[0]).shape == (16000,)


def test_download_extract_and_skip(tmp_path, monkeypatch):
    from src import asr_data
    write_slr(tmp_path / "src", n_spk=4, per=2)
    blobs = {}
    files = sorted(p for p in (tmp_path / "src").rglob("*") if p.is_file())
    for i, name in enumerate(("asr_bengali_0.zip", "asr_bengali_1.zip")):          # tsv in both, audio split in two
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for k, p in enumerate(files):
                if p.suffix == ".tsv" or k % 2 == i:
                    z.write(p, p.relative_to(tmp_path / "src"))
        blobs[name] = buf.getvalue()
    calls = []

    def fake(url, dst):
        calls.append(url)
        Path(dst).write_bytes(blobs[url.rsplit("/", 1)[-1]])
    monkeypatch.setattr(asr_data, "_download", fake)
    cfg = _cfg(tmp_path, local_dirs=[str(tmp_path / "none")], download=True, zips=tuple(blobs), download_workers=2)
    df = asr_data.locate(cfg)
    assert len(df) == 8 and len(calls) == 2 and not list((tmp_path / "dl" / "zips").glob("*.zip"))
    asr_data.locate(cfg)                                                           # second session: nothing re-downloaded
    assert len(calls) == 2


def test_training_resume_is_exact(slr, tiny_whisper):
    import shutil

    import torch
    from src import asr, asr_data
    from src.store import LocalStore
    torch.set_num_threads(1)
    cfg = _cfg(slr, asr_model=tiny_whisper)
    df = asr_data.split(asr_data.locate(cfg), cfg)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    full = asr.train(cfg, tr, va, slr / "a", LocalStore(slr / "b1"))
    cfg.stop_after_steps = 3
    st = LocalStore(slr / "b2")
    assert asr.train(cfg, tr, va, slr / "c", st) is None
    shutil.rmtree(slr / "c")
    cfg.stop_after_steps = 0
    res = asr.train(cfg, tr, va, slr / "c", st)
    assert res[3] == full[3] and (res[2]["source"] == "checkpoint").sum() == 1
    a, b = full[0].state_dict(), res[0].state_dict()
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-5) for k in a)
    out = asr.WhisperASR(res[0], res[1], "cpu", "bn", 4).transcribe([np.zeros(16000, np.float32)] * 3, max_new_tokens=4)
    assert len(out) == 3


def test_keyword_scoring():
    from src.assistant import QA
    from src.evaluate import answer_ok, cer, wer
    assert answer_ok("বাংলাদেশের রাজধানী ঢাকা।", ["ঢাকা"]) and answer_ok("উত্তর ৪২", ["42", "বিয়াল্লিশ"])
    assert not answer_ok("জানি না", ["ঢাকা"])
    assert len(QA) == 40 and all(kw for _, kw in QA)
    assert wer(["a b c"], ["a b d"]) == pytest.approx(1 / 3) and cer(["abc"], ["abd"]) == pytest.approx(1 / 3)


@pytest.mark.parametrize("mode", ["run", "notebook"])
def test_pipeline(slr, tiny_whisper, mode):
    from src.llm import FakeLLM
    from src.tts import FakeTTS
    cfg = _cfg(slr, asr_model=tiny_whisper, asr_baselines=(tiny_whisper,))
    kw = dict(llm_factory=lambda: FakeLLM(lambda q: "বাংলাদেশের রাজধানী ঢাকা।"), tts_factory=FakeTTS)
    if mode == "run":
        from src.pipeline import run
        s = run(cfg, **kw)
    else:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from nbsteps import exec_steps
        s = exec_steps(Path(__file__).resolve().parents[1] / "src" / "pipeline.py", cfg, **kw)["result"]
    res = pd.DataFrame(s["asr"])
    assert len(res) == 2 and res.wer.notna().all()
    qa = pd.DataFrame(s["qa"]).set_index("input")
    assert qa.loc["text question (no ASR)", "answer_accuracy"] == pytest.approx(1 / 40)   # only the capital question
    out = Path(cfg.work_dir)
    for f in ("model/whisper_small_bn_slr53.pth", "model/hf/config.json", "report/REPORT.md", "report/audio/q1_answer.wav",
              "report/figures/whisper_training.png"):
        assert (out / f).exists(), f
