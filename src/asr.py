"""Whisper for Bangla: batched transcription and a resumable full fine-tune (fp16 autocast, gradient checkpointing,
8-bit AdamW when bitsandbytes is present, deterministic data order -> exact resume from any step)."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .asr_data import SR, load_audio, norm_text
from .evaluate import cer, wer

log = logging.getLogger(__name__)


def load(model_id, device, fp16=True, language="bengali"):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(model_id)
    proc.tokenizer.set_prefix_tokens(language=language, task="transcribe")
    dt = torch.float16 if (fp16 and str(device).startswith("cuda")) else torch.float32
    m = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dt) if _old_tf() else \
        WhisperForConditionalGeneration.from_pretrained(model_id, dtype=dt)
    return m.to(device).eval(), proc


def _old_tf():
    import transformers
    from packaging.version import Version
    return Version(transformers.__version__) < Version("4.56")


class WhisperASR:
    def __init__(self, model, proc, device, language="bn", batch=32, name="whisper"):
        self.m, self.p, self.dev, self.lang, self.batch, self.name = model, proc, device, language, batch, name

    @torch.no_grad()
    def transcribe(self, audios, max_new_tokens=160):
        out = []
        dt = next(self.m.parameters()).dtype
        for i in range(0, len(audios), self.batch):
            feats = self.p.feature_extractor([a for a in audios[i:i + self.batch]], sampling_rate=SR, return_tensors="pt")
            x = feats.input_features.to(self.dev, dt)
            ids = self.m.generate(x, language=self.lang, task="transcribe", max_new_tokens=max_new_tokens)
            out += [t.strip() for t in self.p.batch_decode(ids, skip_special_tokens=True)]
        return out

    def transcribe_paths(self, paths, **kw):
        res = []
        for i in range(0, len(paths), 256):
            res += self.transcribe([load_audio(p) for p in paths[i:i + 256]], **kw)
        return res


def score(hyps, refs) -> dict:
    h, r = [norm_text(x) for x in hyps], [norm_text(x) for x in refs]
    return dict(wer=wer(h, r), cer=cer(h, r), n=len(r))


# ------------------------------------------------------------------ training
class SpeechSet(torch.utils.data.Dataset):
    def __init__(self, paths, texts, proc):
        self.paths, self.texts, self.p = list(paths), list(texts), proc

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = load_audio(self.paths[i])
        f = self.p.feature_extractor(a, sampling_rate=SR, return_tensors="np").input_features[0]
        return f.astype(np.float32), self.p.tokenizer(self.texts[i]).input_ids


class Collate:
    def __init__(self, start_id):
        self.start = start_id

    def __call__(self, batch):
        x = torch.from_numpy(np.stack([b[0] for b in batch]))
        L = max(len(b[1]) for b in batch)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        for i, (_, ids) in enumerate(batch):
            lab[i, :len(ids)] = torch.tensor(ids)
        if (lab[:, 0] == self.start).all():                    # the model prepends decoder_start itself
            lab = lab[:, 1:]
        return x, lab


class ResumeSampler(torch.utils.data.Sampler):
    """Endless, deterministic stream of indices (new permutation each epoch), starting at sample `pos`."""

    def __init__(self, n, seed, pos):
        self.n, self.seed, self.pos = n, seed, pos

    def __iter__(self):
        ep, off = divmod(self.pos, self.n)
        while True:
            perm = np.random.default_rng(self.seed + ep).permutation(self.n)
            yield from (int(i) for i in perm[off:])
            ep, off = ep + 1, 0

    def __len__(self):
        return 1 << 62


def _save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _optimizer(params, lr):
    try:
        import bitsandbytes as bnb
        if torch.cuda.is_available():
            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.01), "adamw8bit"
    except Exception:
        pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=0.01), "adamw"


def train(cfg, tr: pd.DataFrame, va: pd.DataFrame, out_dir: Path, store=None, device="cpu"):
    """-> (best model, processor, history, best_step) or None when paused."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cuda = str(device).startswith("cuda")
    proc = WhisperProcessor.from_pretrained(cfg.asr_model)
    proc.tokenizer.set_prefix_tokens(language=cfg.language, task="transcribe")
    torch.manual_seed(cfg.seed)
    model = WhisperForConditionalGeneration.from_pretrained(cfg.asr_model).to(device)
    model.config.use_cache = False
    use_ckpt = bool(cfg.grad_ckpt)
    if use_ckpt:
        model.gradient_checkpointing_enable()
    if cfg.freeze_encoder:
        model.model.encoder.requires_grad_(False)
    model.generation_config.language, model.generation_config.task = cfg.language, "transcribe"
    model.generation_config.forced_decoder_ids = None
    keep = [len(proc.tokenizer(t).input_ids) <= 440 for t in tr.text]
    tr = tr[keep].reset_index(drop=True)
    opt, opt_name = _optimizer([p for p in model.parameters() if p.requires_grad], cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / cfg.warmup, max(0.0, (cfg.max_steps - s) / max(cfg.max_steps - cfg.warmup, 1))))
    scaler = torch.amp.GradScaler(enabled=cuda)
    fp = hashlib.sha1(json.dumps(dict(m=cfg.asr_model, n=len(tr), lr=cfg.lr, bs=cfg.batch_size, ga=cfg.grad_accum, w=cfg.warmup,
                                      s=cfg.seed, T=cfg.max_steps, o=opt_name, l=cfg.language,
                                      **({"fe": True} if cfg.freeze_encoder else {})),
                                 sort_keys=True).encode()).hexdigest()[:8]
    key = f"ckpt/{cfg.run_name}-whisper-{fp}/last.pt"
    local = out_dir / "last.pt"
    st = dict(step=0, best=math.inf, best_step=0, hist=[], best_state=None)
    if not local.exists() and store is not None and store.get(key, local):
        log.info("RESUME: Whisper checkpoint downloaded from %s", store.uri(key))
    if local.exists():
        ck = torch.load(local, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        st = ck["state"]
        for h in st["hist"]:
            h["source"] = "checkpoint"
        log.info("resumed at step %d / %d (best val WER %.4f @ %d)", st["step"], cfg.max_steps, st["best"], st["best_step"])
        del ck
    vs = va.sample(min(cfg.val_max, len(va)), random_state=cfg.seed) if len(va) else va
    v_audio = [load_audio(p) for p in vs.path]

    def validate():
        model.eval(); model.config.use_cache = True
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            hyp = WhisperASR(model, proc, device, "bn", cfg.eval_batch).transcribe(v_audio)
        model.train(); model.config.use_cache = False
        return score(hyp, list(vs.text))

    def save():
        _save(local, dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), state=st))
        if store is not None:
            store.put(local, key)

    ds = SpeechSet(tr.path, tr.text, proc)
    dl = None if st["step"] >= cfg.max_steps else torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, sampler=ResumeSampler(len(ds), cfg.seed, st["step"] * cfg.batch_size * cfg.grad_accum),
                                     num_workers=cfg.num_workers, collate_fn=Collate(model.config.decoder_start_token_id),
                                     pin_memory=cuda, persistent_workers=False, prefetch_factor=4 if cfg.num_workers else None)
    it = iter(dl) if dl is not None else None
    model.train()
    t0, run, nb, here = time.time(), 0.0, 0, 0
    t_sess, step0 = time.time(), st["step"]
    while st["step"] < cfg.max_steps:
        batches = [next(it) for _ in range(cfg.grad_accum)]
        for attempt in range(2):
            try:
                torch.manual_seed(cfg.seed + 7919 * st["step"])   # dropout stream fixed per step -> exact resume
                step_loss = 0.0
                for x, lab in batches:
                    with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                        loss = model(input_features=x.to(device, non_blocking=True),
                                     labels=lab.to(device, non_blocking=True)).loss / cfg.grad_accum
                    scaler.scale(loss).backward()
                    step_loss += loss.item()
                break
            except torch.cuda.OutOfMemoryError:
                if attempt or use_ckpt:
                    raise
                loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                model.gradient_checkpointing_enable()
                use_ckpt = True
                log.warning("CUDA out of memory without gradient checkpointing -> switched it on and retried the step")
        run += step_loss
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        st["step"] += 1; here += 1; nb += 1
        if st["step"] % cfg.log_every == 0:
            sps = (time.time() - t_sess) / max(st["step"] - step0, 1)
            log.info("step %d/%d  loss %.4f  %.2f s/step  ~%.0f min left%s", st["step"], cfg.max_steps, step_loss, sps,
                     sps * (cfg.max_steps - st["step"]) / 60,
                     f" (this session pauses in {cfg.stop_after_steps - here} steps)" if cfg.stop_after_steps else "")
        last = st["step"] >= cfg.max_steps
        pause = bool(cfg.stop_after_steps) and here >= cfg.stop_after_steps and not last
        if st["step"] % cfg.eval_every == 0 or last:          # not at a pause: best-step choice stays identical
            v = validate() if len(vs) else {"wer": math.nan, "cer": math.nan}
            if v["wer"] < st["best"]:
                st.update(best=v["wer"], best_step=st["step"],
                          best_state={k: t.detach().to("cpu", torch.float16) for k, t in model.state_dict().items()})
            st["hist"].append(dict(step=st["step"], train_loss=run / max(nb, 1), val_wer=v["wer"], val_cer=v["cer"],
                                   lr=sched.get_last_lr()[0], sec=round(time.time() - t0, 1), source="this session"))
            log.info("step %d/%d loss %.4f | val WER %.4f CER %.4f", st["step"], cfg.max_steps, run / max(nb, 1), v["wer"], v["cer"])
            run, nb, t0 = 0.0, 0, time.time()
        if st["step"] % cfg.ckpt_every == 0 or last or pause:
            save()
        if pause:
            pd.DataFrame(st["hist"]).to_csv(out_dir / "history.csv", index=False)
            log.info("paused after %d steps this session (%d/%d); run again to continue", here, st["step"], cfg.max_steps)
            return None
    pd.DataFrame(st["hist"]).to_csv(out_dir / "history.csv", index=False)
    if st["best_state"] is not None:
        model.load_state_dict({k: v.float() for k, v in st["best_state"].items()})
    model.config.use_cache = True
    model.eval()
    return model, proc, pd.DataFrame(st["hist"]), st["best_step"]


def history(out_dir) -> pd.DataFrame:
    f = Path(out_dir) / "history.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame({"info": ["no training history yet"]})
