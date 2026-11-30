# Bangla Voice Assistant — Whisper → LLM → TTS 🎙️

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/bangla-voice-assistant/main/.github/health/badge.json)

Ask a question in Bangla by voice and hear the answer in Bangla:

**speech → Whisper-small (fine-tuned on OpenSLR 53) → Qwen2.5-7B-Instruct (4-bit) → MMS-TTS Bengali → speech**

- **All of OpenSLR 53.** ~196 k utterances from Bangladeshi speakers, attached or downloaded automatically from the
  OpenSLR mirrors. Downloads run in parallel, resume after a break, and each archive is deleted after extraction.
- **Speaker-disjoint split.** Test speakers are never heard in training. The fine-tuned model is compared with
  **zero-shot Whisper-small** and **zero-shot Whisper-large-v3-turbo** on the same test utterances (WER / CER).
- **Resume anywhere.**
  - Training: full fine-tune with fp16 autocast, gradient checkpointing and 8-bit AdamW. The data order and the
    dropout stream are deterministic, so a resumed run matches an uninterrupted one exactly.
  - Checkpoints: the full state goes to your GCS bucket (created on first use) every 500 steps.
  - Long training: `stop_after_steps` splits it over Kaggle sessions.
- **The whole assistant is measured, not just ASR.** The benchmark has 40 Bangla questions with accepted answer
  keywords (Bangladesh facts, science, arithmetic). Each question is:
  1. spoken by MMS-TTS,
  2. transcribed (zero-shot vs fine-tuned Whisper),
  3. answered by the LLM,
  4. spoken back.

  The report gives answer accuracy (text question vs spoken question), question CER, TTS round-trip CER, and the
  latency of each stage.

## Run on Kaggle (~4–5 h on one T4, over two sessions)
1. Import `notebooks/kaggle_run.ipynb`. Set GPU T4 and Internet On.
2. Optional:
   - **Data:** attach an OpenSLR 53 copy (any folder with `utt_spk_text.tsv`) to skip the ~15 GB download.
   - **Checkpoints:** add the GCS add-on (Cloud Storage) and keep `project_id`. Each session trains 3000 steps
     (`stop_after_steps`), then Run All again to continue.
   - **Publishing:** add the `HF_TOKEN` secret and set `HF_USER`.
3. When it finishes, download `results_for_github.zip` and unzip it here as `results/`.

## Streamlit demo (microphone)
```bash
pip install -r requirements.txt
MODEL_ID=HF_USER/whisper-small-bn-openslr53 streamlit run app/streamlit_app.py
# LLM: OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL (any OpenAI-compatible endpoint), else LLM_MODEL locally
```

## Model files
- `whisper_small_bn_slr53.pth`: fine-tuned Whisper-small weights (fp16 state dict) + base model, language, best step,
  test scores.
- `hf/`: the same model + processor in transformers format (published to the Hub).

## Results
See **[results/REPORT.md](results/REPORT.md)**. It has the WER / CER table, training curves and example
transcripts. It also has spoken-QA accuracy, latency and two sample turns as audio.

## Local / CI
```bash
python -m pytest -q             # fake OpenSLR layout + tiny Whisper: data, download/resume, exact training resume, pipeline + notebook
python tools/build_notebook.py  # regenerate the Kaggle notebook after editing the code
```
CI: `move_to_.github/workflows/` → move to `.github/workflows/`.

## Data, models & licences
- **OpenSLR 53:** Kjartansson et al., *Crowd-Sourced Speech Corpora for Javanese, Sundanese, Sinhala, Nepali, and
  Bangladeshi Bengali*, SLTU 2018. CC BY-SA 4.0, so the fine-tuned weights are shared under the same licence.
- **Whisper:** OpenAI, MIT.
- **Qwen2.5-Instruct:** Apache 2.0.
- **MMS-TTS:** `facebook/mms-tts-ben`, **CC BY-NC 4.0, non-commercial only**.

**Limitations**
- OpenSLR 53 is read speech, so spontaneous, noisy or strongly regional speech is harder.
- The spoken questions use a synthetic voice.
- LLM answers can be wrong. The assistant is a demo, not a source of medical, legal or financial advice.
