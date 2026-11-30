"""WER / CER (Levenshtein over words / characters) and the spoken-QA keyword check."""
from __future__ import annotations

import unicodedata


def _lev(a, b):
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i]
            for j, y in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
            prev = cur
        return prev[-1]


def wer(hyp, ref):
    return float(sum(_lev(h.split(), r.split()) for h, r in zip(hyp, ref)) / max(sum(len(r.split()) for r in ref), 1))


def cer(hyp, ref):
    return float(sum(_lev(h, r) for h, r in zip(hyp, ref)) / max(sum(len(r) for r in ref), 1))


BN2EN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def answer_ok(answer: str, keywords) -> bool:
    """True if any accepted keyword (Bangla / English / digit forms) occurs in the answer."""
    a = unicodedata.normalize("NFC", answer or "").translate(BN2EN).lower().replace(" ", "")
    return any(unicodedata.normalize("NFC", k).translate(BN2EN).lower().replace(" ", "") in a for k in keywords)
