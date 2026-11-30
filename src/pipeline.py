"""OpenSLR 53 -> zero-shot Whisper baselines -> Whisper-small fine-tune (resumable) -> test WER / CER -> voice
assistant (Whisper -> LLM -> MMS-TTS) on a spoken Bangla QA benchmark -> .pth + report."""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import asr, asr_data, report
from .assistant import QA, VoiceAssistant, chat_messages
from .config import Config
from .evaluate import answer_ok, cer

log = logging.getLogger("voice")


def _hf_token(cfg):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(cfg.hf_token_secret)
    except Exception:
        return os.environ.get(cfg.hf_token_secret)


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cached(store, out, name, compute):
    f = Path(out) / "preds" / f"{name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists() and store is not None:
        store.get(f"preds/{f.name}", f)
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    res = compute()
    f.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    if store is not None:
        store.put(f, f"preds/{f.name}")
    return res


def run(cfg: Config, llm_factory=None, tts_factory=None) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for d_ in ("figures", "model", "report", "tables"):
        (out / d_).mkdir(parents=True, exist_ok=True)
    store = None
    if cfg.project_id or cfg.local_store:
        from .store import make_store
        store = make_store(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # %% OpenSLR 53 | All ~196 k Bangla utterances (attached input or downloaded from the OpenSLR mirrors, ~15 GB); speaker-disjoint train / val / test split.
    # show: data_tab
    df = asr_data.split(asr_data.locate(cfg), cfg)
    data_tab = asr_data.summary(df)
    te = df[df.split == "test"]
    te = te.sample(min(cfg.test_max, len(te)), random_state=cfg.seed) if cfg.test_max else te
    test_key = hashlib.sha1("".join(te.id).encode()).hexdigest()[:8]

    # %% Zero-shot Whisper baselines | Off-the-shelf Whisper models transcribing the test speakers with the language fixed to Bangla (outputs cached in the bucket).
    # show: res
    rows, hyps = [], {}
    for mid in cfg.asr_baselines:
        def compute(mid=mid):
            m, p = asr.load(mid, device, language=cfg.language)
            h = asr.WhisperASR(m, p, device, "bn", cfg.eval_batch, mid).transcribe_paths(list(te.path))
            del m
            _free()
            return h
        name = mid.split("/")[-1] + " (zero-shot)"
        hyps[name] = _cached(store, out, f"zs_{mid.replace('/', '_')}_{test_key}", compute)
        rows.append(dict(model=name, **asr.score(hyps[name], list(te.text))))
    res = pd.DataFrame(rows)

    # %% Fine-tune Whisper (resumable) | Full fine-tune of Whisper-small on every training utterance (~1 epoch), fp16 + gradient checkpointing; validation WER every 1000 steps (best kept); full state to the bucket every 500 steps.
    # show: hist.tail(8)
    got = asr.train(cfg, df[df.split == "train"], df[df.split == "val"], out / "whisper", store, device)
    if got is None:
        return {"status": "paused: Whisper checkpoint saved to the bucket - Run All again to continue"}
    model, proc, hist, best_step = got
    report.history_plot(hist, out / "figures" / "whisper_training.png")

    # %% Fine-tuned Whisper on the test speakers | Same test utterances as the baselines; WER and CER after Bangla normalisation (punctuation removed).
    # show: res
    # show: examples
    model = model.half().to(device) if device.type == "cuda" else model
    ft = asr.WhisperASR(model, proc, device, "bn", cfg.eval_batch, "fine-tuned")
    name = cfg.asr_model.split("/")[-1] + " fine-tuned (ours)"
    hyps[name] = _cached(store, out, f"ft_{cfg.run_name}_{best_step}_{test_key}", lambda: ft.transcribe_paths(list(te.path)))
    rows.append(dict(model=name, **asr.score(hyps[name], list(te.text))))
    res = pd.DataFrame(rows).sort_values("wer")
    res.to_csv(out / "tables" / "asr_test.csv", index=False)
    ex = te.head(8)
    examples = pd.DataFrame({"reference": list(ex.text), **{k: v[:8] for k, v in hyps.items()}})

    # %% Voice assistant on spoken questions | 40 Bangla questions are spoken by MMS-TTS, transcribed (zero-shot vs fine-tuned Whisper), answered by the LLM and spoken back; answers are checked against accepted keywords.
    # show: qa_tab
    # show: lat
    if tts_factory is None:
        from .tts import MMSTTS
        tts_factory = lambda: MMSTTS(cfg.tts_model, device, cfg.seed)
    if llm_factory is None:
        from .llm import HFChat
        llm_factory = lambda: HFChat(cfg.llm_model, load_4bit=cfg.llm_4bit, batch=8)
    tts = tts_factory()
    from .tts import resample
    q_audio = [resample(*tts(q)) for q, _ in QA]
    zs_mid = cfg.asr_baselines[0]
    zm, zp = asr.load(zs_mid, device, language=cfg.language)
    asr_q = {"zero-shot " + zs_mid.split("/")[-1]: asr.WhisperASR(zm, zp, device, "bn", cfg.eval_batch).transcribe(q_audio),
             "fine-tuned (ours)": ft.transcribe(q_audio)}
    del zm
    _free()
    llm = llm_factory()
    qs = [q for q, _ in QA]
    ans = {"text question (no ASR)": llm.generate([chat_messages(q) for q in qs], max_new_tokens=cfg.max_answer_tokens)}
    for k, tr in asr_q.items():
        ans[f"spoken → {k}"] = llm.generate([chat_messages(q) for q in tr], max_new_tokens=cfg.max_answer_tokens)
    qa_rows = []
    for k, a in ans.items():
        src = asr_q.get(k.replace("spoken → ", ""), qs)
        qa_rows.append(dict(input=k, question_cer=cer(src, qs) if src is not qs else 0.0,
                            answer_accuracy=float(np.mean([answer_ok(x, kw) for x, (_, kw) in zip(a, QA)]))))
    qa_tab = pd.DataFrame(qa_rows)
    best_ans = ans["spoken → fine-tuned (ours)"]
    back = ft.transcribe([resample(*tts(a)) for a in best_ans])                # TTS intelligibility: speak, re-transcribe
    tts_cer = cer(back, [" ".join(a.split()) for a in best_ans])
    va = VoiceAssistant(ft, llm, tts, cfg.max_answer_tokens)
    runs = [va.respond(q_audio[i]) for i in range(3)]
    lat = pd.DataFrame([{k: round(r[k], 2) for k in ("asr_s", "llm_s", "tts_s")} for r in runs]).mean().to_frame("seconds (mean of 3)").T
    adir = out / "report" / "audio"
    adir.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    for i, r in enumerate(runs[:2]):
        sf.write(adir / f"q{i + 1}_question.wav", q_audio[i], 16_000)
        sf.write(adir / f"q{i + 1}_answer.wav", r["audio"], r["sr"])
    qa_detail = pd.DataFrame({"question": qs, "heard (fine-tuned)": asr_q["fine-tuned (ours)"], "answer": best_ans,
                              "correct": [answer_ok(x, kw) for x, (_, kw) in zip(best_ans, QA)]})
    qa_detail.to_csv(out / "tables" / "spoken_qa.csv", index=False)
    llm.close()
    _free()

    # %% Export + report | Fine-tuned Whisper as `.pth` (fp16 state dict) and as a Hugging Face folder, tables, report, sample audio; optional Hub upload; copy to the bucket.
    md = out / "model"
    torch.save(dict(state_dict={k: v.half().cpu() for k, v in model.state_dict().items()}, base_model=cfg.asr_model,
                    language=cfg.language, best_step=int(best_step), test=res.to_dict("records")), md / "whisper_small_bn_slr53.pth")
    model.save_pretrained(md / "hf")
    proc.save_pretrained(md / "hf")
    s = dict(data=data_tab.to_dict("records"), asr=res.to_dict("records"), qa=qa_tab.to_dict("records"), tts_roundtrip_cer=tts_cer,
             latency=lat.to_dict("records")[0], best_step=int(best_step), test_n=len(te), device=str(device),
             llm=cfg.llm_model, tts=cfg.tts_model, runtime_min=round((time.time() - t0) / 60, 1), config=cfg.to_dict())
    (out / "metrics.json").write_text(json.dumps(s, indent=1, default=float), encoding="utf-8")
    report.build(out, s, data_tab, res, examples, qa_tab, qa_detail, lat)
    import shutil
    for f in ("asr_test.csv", "spoken_qa.csv"):
        shutil.copy(out / "tables" / f, out / "report" / f)
    tok_hf = _hf_token(cfg)
    if tok_hf and (cfg.hub_model_repo or cfg.hub_space_repo):
        from .hub import push_all
        s["hub"] = push_all(cfg, out, tok_hf)
    if store is not None:
        store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
        store.put(md / "whisper_small_bn_slr53.pth", f"runs/{cfg.run_name}/model/whisper_small_bn_slr53.pth")
    log.info("DONE in %.1f min | %s", s["runtime_min"], res[["model", "wer", "cer"]].round(4).to_dict("records"))
    return s
