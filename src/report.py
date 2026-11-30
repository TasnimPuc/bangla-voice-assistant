"""Figures + results/REPORT.md (aggregate scores, public test transcripts, two sample audio clips)."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def history_plot(h: pd.DataFrame, path):
    if "step" not in h:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].plot(h["step"], h["train_loss"], marker=".", lw=1)
    ax[0].set_title("training loss", loc="left"); ax[0].set_xlabel("step")
    ax[1].plot(h["step"], 100 * h["val_wer"], marker=".", lw=1, label="WER")
    ax[1].plot(h["step"], 100 * h["val_cer"], marker=".", lw=1, label="CER")
    ax[1].set_title("validation speakers (%)", loc="left"); ax[1].set_xlabel("step"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def build(out: Path, s: dict, data_tab, res, examples, qa_tab, qa_detail, lat):
    rep = Path(out) / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in Path(out, "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    audio = "\n".join(f"- [{p.name}](audio/{p.name})" for p in sorted((rep / "audio").glob("*.wav")))
    md = f"""# Bangla Voice Assistant — results

Speech → **Whisper-small fine-tuned on OpenSLR 53** → {s['llm']} → {s['tts']} → speech.
Best checkpoint: step {s['best_step']:,}. Device: {s['device']} · runtime {s['runtime_min']} min.

## Data (OpenSLR 53, speaker-disjoint split)
{data_tab.to_markdown(index=False)}

## Speech recognition on {s['test_n']:,} test utterances (speakers never heard in training)
WER / CER after Unicode NFC, punctuation (incl. ।) removed. Lower is better.

{res.to_markdown(index=False, floatfmt='.4f')}

![training](figures/whisper_training.png)

**Examples**
{examples.to_markdown(index=False)}

## Assistant on spoken questions
{len(qa_detail)} Bangla questions with accepted answer keywords, spoken by MMS-TTS (synthetic voice), transcribed,
answered by the LLM. *question_cer* = how well the question was heard.

{qa_tab.to_markdown(index=False, floatfmt='.3f')}

TTS intelligibility: the fine-tuned Whisper re-transcribes the spoken answers with **CER {s['tts_roundtrip_cer']:.3f}**.

Latency per turn on {s['device']}:
{lat.to_markdown(index=False, floatfmt='.2f')}

Sample turns: 
{audio}

<details><summary>All spoken-QA answers (fine-tuned ASR)</summary>

{qa_detail.to_markdown(index=False)}
</details>

## Notes
- OpenSLR 53 is read speech from crowd-sourced Bangladeshi speakers; spontaneous or noisy speech will be harder.
- The spoken questions use a synthetic voice, so they test the pipeline, not real users' accents.
- MMS-TTS is CC BY-NC 4.0 (non-commercial use only).
"""
    (rep / "REPORT.md").write_text(md, encoding="utf-8")
