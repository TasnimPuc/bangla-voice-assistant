---
library_name: transformers
base_model: openai/whisper-small
language: [bn]
tags: [automatic-speech-recognition, whisper, bangla, bengali, openslr]
datasets: [openslr-53]
license: cc-by-sa-4.0   # follows the training data (OpenSLR 53, CC BY-SA 4.0); base Whisper weights are MIT
pipeline_tag: automatic-speech-recognition
---
# Whisper-small fine-tuned for Bangla (OpenSLR 53)

Full fine-tune of `openai/whisper-small` on the OpenSLR 53 *Large Bengali ASR training data set* (~196 k crowd-sourced
utterances, Bangladeshi speakers, CC BY-SA 4.0). The split is speaker-disjoint, so test speakers are never heard in
training.

```python
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="THIS_REPO", generate_kwargs={"language": "bn", "task": "transcribe"})
asr("question.wav")["text"]
```

- `whisper_small_bn_slr53.pth`: the same weights as an fp16 state dict (+ base model, language, best step, test scores).
- Test WER / CER against zero-shot Whisper-small and Whisper-large-v3-turbo, and the voice-assistant results, are in
  `results/REPORT.md` of the GitHub repo.
- Limits: OpenSLR 53 is read speech, so spontaneous, noisy, or dialect-heavy speech will be harder.
