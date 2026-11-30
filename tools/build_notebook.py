"""Builds notebooks/kaggle_run.ipynb from the repo (self-contained). Run: python tools/build_notebook.py"""
from pathlib import Path

import sys

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbsteps import cells as step_cells  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# Bangla Voice Assistant — Whisper (fine-tuned) → LLM → MMS-TTS (Kaggle)

**Before Run All:** GPU **T4** · Internet **On**. OpenSLR 53 (~15 GB) is downloaded from the OpenSLR mirrors unless a
copy with `utt_spk_text.tsv` is attached as an input. Optional: Add-ons → Google Cloud Services → tick
**Cloud Storage** (Whisper checkpoints every 500 steps + cached transcripts → resume), and the secret `HF_TOKEN` to
publish the fine-tuned Whisper and a demo Space.

Pipeline (~4–5 h on a T4 in total, split over sessions with `stop_after_steps`): OpenSLR 53 → zero-shot
Whisper-small / large-v3-turbo baselines → Whisper-small fine-tune (~1 epoch, resumable) → test WER / CER →
voice assistant (Qwen2.5-7B 4-bit + MMS-TTS) on 40 spoken Bangla questions → `.pth` + report."""

INSTALL = """!pip install -q soundfile rapidfuzz uroman -U bitsandbytes accelerate "huggingface_hub>=1.3,<2.0" 2>&1 | tail -1
import importlib.metadata as md, torch, shutil
print({p: md.version(p) for p in ("torch", "transformers", "bitsandbytes", "soundfile")},
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
      "| free disk /tmp: %.0f GB" % (shutil.disk_usage("/tmp").free / 1e9))"""

CONFIG = """import sys
sys.path.insert(0, "/kaggle/working/repo")
from src.config import Config

HF_USER = "YOUR_HF_USERNAME"          # <-- set to publish model + demo (needs HF_TOKEN secret)
publish = HF_USER != "YOUR_HF_USERNAME"
cfg = Config(
    work_dir="/kaggle/working/voice",
    project_id="mimic-cxr-training",   # GCS bucket for checkpoints + transcripts ("" to skip); created if missing
    max_steps=6200,                    # ~1 epoch over all ~188 k training utterances (32 per step)
    stop_after_steps=3000,             # pause after 3000 steps per session -> Run All again to continue; 0 = no pause
    grad_ckpt=False,                   # faster; turns itself on if the GPU runs out of memory
    freeze_encoder=False,              # True = decoder-only fine-tune, ~2x faster, somewhat higher WER
    hub_model_repo=f"{HF_USER}/whisper-small-bn-openslr53" if publish else "",
    hub_space_repo=f"{HF_USER}/bangla-voice-assistant" if publish else "",
)
if cfg.project_id:
    from src.gcp import check_access
    check_access(cfg.project_id, ("gcs",))"""

SHOW = """import re, shutil, glob
from IPython.display import Markdown, Image, display
rep = f"{cfg.work_dir}/report"
md = open(f"{rep}/REPORT.md", encoding="utf-8").read()
display(Markdown(re.sub(r"!\\[.*?\\]\\(figures/.*?\\)", "", md)))
for f in sorted(glob.glob(f"{rep}/figures/*.png")) + sorted(glob.glob(f"{rep}/figures/*.jpg")):
    display(Image(filename=f))
shutil.make_archive("/kaggle/working/results_for_github", "zip", rep)
print("Results zip  : /kaggle/working/results_for_github.zip -> unzip into the repo as results/")
print("Model files  :", sorted(glob.glob(f"{cfg.work_dir}/model/*")))"""


def main():
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_markdown_cell("## 1 · Setup"), nbf.v4.new_code_cell(INSTALL),
             nbf.v4.new_markdown_cell("## 2 · Project code\nThese cells write the package to `/kaggle/working/repo`. "
                                      "No need to edit them; the steps further down call this code."),
             nbf.v4.new_code_cell("!mkdir -p /kaggle/working/repo/src /kaggle/working/repo/app /kaggle/working/repo/space")]
    files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "app").glob("*.py")) + sorted((ROOT / "space").glob("*"))
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/repo/{rel}\n" + f.read_text(encoding="utf-8")))
    cells += [nbf.v4.new_markdown_cell("## 3 · Config\nChange only this cell."), nbf.v4.new_code_cell(CONFIG)]
    steps, n = step_cells(ROOT / "src" / "pipeline.py", 4)
    cells += steps + [nbf.v4.new_markdown_cell(f"## {n} · Results report\nAggregate results only (safe for GitHub)."),
                      nbf.v4.new_code_cell(SHOW)]
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    nbf.write(nb, ROOT / "notebooks" / "kaggle_run.ipynb")
    print("wrote notebooks/kaggle_run.ipynb")


if __name__ == "__main__":
    main()
