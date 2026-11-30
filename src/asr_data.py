"""OpenSLR 53 (Large Bengali ASR training data): find it under /kaggle/input or download the 16 archives from the
OpenSLR mirrors (parallel, resumable, extracted then deleted), build a manifest, and split by speaker so no test
speaker is heard in training."""
from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
AUDIO = (".flac", ".wav")
PUNCT = re.compile(r"[।॥.,!?;:\"'“”‘’()\[\]{}\-–—/\\|*_~`]+")
SR = 16_000


def norm_text(s: str) -> str:
    """For WER / CER: NFC, punctuation (incl. দাড়ি) removed, Bangla digits kept, single spaces."""
    s = unicodedata.normalize("NFC", str(s)).replace("‌", "").replace("‍", "")
    return " ".join(PUNCT.sub(" ", s).split())


def _download(url, dst: Path):
    import requests
    tmp = dst.with_suffix(".part")
    done = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    with requests.get(url, headers=headers, stream=True, timeout=120) as r:
        if r.status_code == 416:                                 # already complete
            tmp.rename(dst)
            return
        r.raise_for_status()
        mode = "ab" if done and r.status_code == 206 else "wb"
        with open(tmp, mode) as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
    tmp.rename(dst)


def _fetch_one(cfg, name, root: Path):
    flag = root / f".done_{name}"
    if flag.exists():
        return name
    z = root / "zips" / name
    z.parent.mkdir(parents=True, exist_ok=True)
    err = None
    for m in cfg.mirrors:
        try:
            if not z.exists():
                _download(m + name, z)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(root)
            z.unlink()
            flag.touch()
            return name
        except Exception as e:                                   # try the next mirror
            err = e
            if z.exists():
                z.unlink()
    raise RuntimeError(f"could not get {name}: {err}")


def _find_tsv(cfg):
    for d in cfg.local_dirs + [cfg.audio_dir]:
        d = Path(d)
        if d.exists():
            hit = next((p for p in d.rglob("utt_spk_text.tsv")), None)
            if hit is not None:
                return hit
    return None


def locate(cfg) -> pd.DataFrame:
    """-> manifest [id, speaker, text, path]; downloads SLR53 if it is not attached."""
    root = Path(cfg.audio_dir)
    tsv = _find_tsv(cfg)
    audio_roots = [Path(d) for d in cfg.local_dirs if Path(d).exists()]
    have_audio = tsv is not None and any(next(r.rglob("*.flac"), None) is not None for r in audio_roots + [root] if r.exists())
    if not have_audio:
        local_zips = [p for d in audio_roots for p in d.rglob("asr_bengali_*.zip")]
        root.mkdir(parents=True, exist_ok=True)
        if local_zips:
            for z in local_zips:
                if not (root / f".done_{z.name}").exists():
                    with zipfile.ZipFile(z) as zf:
                        zf.extractall(root)
                    (root / f".done_{z.name}").touch()
        elif cfg.download:
            log.info("downloading OpenSLR 53 (16 x ~0.9 GB) to %s", root)
            with ThreadPoolExecutor(cfg.download_workers) as ex:
                for n in ex.map(lambda n: _fetch_one(cfg, n, root), cfg.zips):
                    log.info("  %s ready", n)
        else:
            raise FileNotFoundError("OpenSLR 53 not found; attach it or set download=True")
        tsv = _find_tsv(cfg)
        audio_roots.append(root)
    if tsv is None:
        raise FileNotFoundError("utt_spk_text.tsv not found")
    files = {}
    for r in {tsv.parent, *audio_roots}:
        for p in r.rglob("*"):
            if p.suffix.lower() in AUDIO:
                files.setdefault(p.stem, str(p))
    df = pd.read_csv(tsv, sep="\t", header=None, names=["id", "speaker", "text"], dtype=str, quoting=3).dropna()
    df["path"] = df["id"].map(files)
    miss = df["path"].isna().sum()
    if miss:
        log.warning("%d utterances listed without audio - dropped", miss)
    df = df.dropna(subset=["path"])
    df["text"] = df["text"].map(lambda s: unicodedata.normalize("NFC", s).strip())
    return df[df.text.str.len() > 0].reset_index(drop=True)


def split(df: pd.DataFrame, cfg) -> pd.DataFrame:
    b = df["speaker"].map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 100)
    df = df.copy()
    df["split"] = np.where(b < cfg.test_pct, "test", np.where(b < cfg.test_pct + cfg.val_pct, "val", "train"))
    return df


def summary(df) -> pd.DataFrame:
    g = df.groupby("split")
    return pd.DataFrame({"utterances": g.size(), "speakers": g.speaker.nunique(),
                         "mean_chars": g.text.apply(lambda s: s.str.len().mean()).round(1)}).reset_index()


def load_audio(path, sr=SR) -> np.ndarray:
    import soundfile as sf
    a, r = sf.read(path, dtype="float32", always_2d=False)
    if a.ndim > 1:
        a = a.mean(1)
    if r != sr:
        from math import gcd

        from scipy.signal import resample_poly
        g = gcd(r, sr)
        a = resample_poly(a, sr // g, r // g).astype(np.float32)
    return a
