"""Source-aware spelling correction.

For each word flagged by EDA:
  1. generate candidate words from the dictionary (SymSpell, within edit distance 2; plus OCR look-alike
     variants for scanned text and a short-form table for typed text);
  2. score each candidate by combining
        - weighted edit distance  : how cheap the change is under the error model for this SOURCE
        - word frequency          : how common the candidate is in English (and course vocabulary)
        - context                 : how often the candidate appears next to its neighbouring words
  3. replace the word with the best candidate if it is close enough; otherwise leave it unchanged.

The source tag decides which error model is used:
  * OCR      : visually similar characters are cheap to confuse (l/1/i, o/0, rn->m, cl->d, vv->w ...)
  * DIGITAL  : neighbouring keyboard keys, missing vowels, doubled letters and swapped letters are cheap;
               common short forms (gud, pls, bcoz ...) are expanded
  * UNIFORM  : every edit costs the same (plain edit distance) - used as a baseline in the evaluation
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd
from symspellpy import SymSpell, Verbosity

from .lexicon import (
    DOMAIN_WORDS,
    SHORT_FORMS,
    TOKEN,
    UNIGRAM_FILE,
    context_pmi,
    log_prob,
    unigram_counts,
)

VOWELS = set("aeiou")
QWERTY = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]


def _keyboard_neighbours() -> dict[str, set[str]]:
    pos = {ch: (r, c) for r, row in enumerate(QWERTY) for c, ch in enumerate(row)}
    nb: dict[str, set[str]] = {ch: set() for ch in pos}
    for a, (ra, ca) in pos.items():
        for b, (rb, cb) in pos.items():
            if a != b and abs(ra - rb) <= 1 and abs(ca - cb) <= 1:
                nb[a].add(b)
    return nb


KEY_NEIGHBOURS = _keyboard_neighbours()

# Characters that OCR confuses because they look alike (observed -> intended, both directions allowed)
OCR_SIMILAR = [("l", "1"), ("l", "i"), ("i", "1"), ("o", "0"), ("s", "5"), ("b", "8"), ("g", "9"),
               ("z", "2"), ("e", "c"), ("u", "v"), ("a", "o"), ("t", "f"), ("n", "h")]
OCR_MULTI = [("rn", "m"), ("cl", "d"), ("vv", "w"), ("li", "h"), ("ii", "u"), ("ri", "n"), ("iii", "m")]
_OCR_PAIRS = {frozenset(p) for p in OCR_SIMILAR}


@dataclass
class ErrorModel:
    """Costs of turning the observed (possibly wrong) word into a candidate."""

    name: str

    def sub(self, observed: str, intended: str) -> float:
        return 1.0

    def ins(self, ch: str, prev: str | None) -> float:  # intended has a letter the observed word lacks
        return 1.0

    def dele(self, ch: str, prev: str | None) -> float:  # observed has an extra letter
        return 1.0

    def trans(self) -> float:
        return 1.0

    multi: list[tuple[str, str, float]] = field(default_factory=list)  # (observed chunk, intended chunk, cost)


class OCRModel(ErrorModel):
    def __init__(self):
        super().__init__("ocr", multi=[(a, b, 0.25) for a, b in OCR_MULTI] + [(b, a, 0.25) for a, b in OCR_MULTI])

    def sub(self, observed, intended):
        return 0.25 if frozenset((observed, intended)) in _OCR_PAIRS else 1.0

    def ins(self, ch, prev):
        return 0.8  # OCR sometimes drops faint strokes

    def dele(self, ch, prev):
        return 0.8  # ... or adds specks

    def trans(self):
        return 1.2  # OCR rarely swaps letters


class DigitalModel(ErrorModel):
    def __init__(self):
        super().__init__("digital")

    def sub(self, observed, intended):
        return 0.4 if intended in KEY_NEIGHBOURS.get(observed, ()) else 1.0

    def ins(self, ch, prev):
        if ch == prev:
            return 0.4  # missed a doubled letter: sesions -> sessions
        return 0.4 if ch in VOWELS else 0.7  # dropped vowels are typical of fast typing: teachng

    def dele(self, ch, prev):
        return 0.4 if ch == prev else 0.8  # extra doubled letter: helpfull -> helpful

    def trans(self):
        return 0.4  # swapped letters: teh -> the


class UniformModel(ErrorModel):
    def __init__(self):
        super().__init__("uniform")


MODELS = {"ocr": OCRModel(), "digital": DigitalModel(), "uniform": UniformModel()}


def weighted_distance(observed: str, intended: str, model: ErrorModel) -> float:
    """Weighted Damerau-Levenshtein (optimal string alignment) distance with multi-character OCR edits."""
    a, b = observed, intended
    n, m = len(a), len(b)
    INF = float("inf")
    d = [[INF] * (m + 1) for _ in range(n + 1)]
    d[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == j == 0:
                continue
            best = INF
            if i > 0:
                best = min(best, d[i - 1][j] + model.dele(a[i - 1], a[i - 2] if i > 1 else None))
            if j > 0:
                best = min(best, d[i][j - 1] + model.ins(b[j - 1], b[j - 2] if j > 1 else (a[i - 1] if i > 0 else None)))
            if i > 0 and j > 0:
                cost = 0.0 if a[i - 1] == b[j - 1] else model.sub(a[i - 1], b[j - 1])
                best = min(best, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1] and a[i - 1] != a[i - 2]:
                best = min(best, d[i - 2][j - 2] + model.trans())
            for obs, intd, cost in model.multi:
                lo, li = len(obs), len(intd)
                if i >= lo and j >= li and a[i - lo:i] == obs and b[j - li:j] == intd:
                    best = min(best, d[i - lo][j - li] + cost)
            d[i][j] = best
    return d[n][m]


@lru_cache(maxsize=1)
def _symspell() -> SymSpell:
    sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
    sym.load_dictionary(UNIGRAM_FILE, term_index=0, count_index=1)
    counts = unigram_counts()
    for w in DOMAIN_WORDS:
        sym.create_dictionary_entry(w, counts[w])
    return sym


def _ocr_variants(word: str) -> set[str]:
    """Undo likely OCR confusions to create extra lookup keys (e.g. exarnples -> examples)."""
    variants = {word}
    for obs, intd in OCR_MULTI + [(b, a) for a, b in OCR_SIMILAR if b.isdigit()] + [("1", "l"), ("0", "o")]:
        for v in list(variants):
            if obs in v:
                variants.add(v.replace(obs, intd))
    for v in list(variants):
        variants.add(v.replace("i", "l"))
    return variants


@dataclass
class Weights:
    distance: float = 3.0
    frequency: float = 0.5
    context: float = 0.3
    max_distance: float = 2.0  # do not accept candidates further than this (weighted)


def _match_case(original: str, corrected: str) -> str:
    if original.isupper() and len(original) > 1:
        return corrected.upper()
    if original[:1].isupper():
        return corrected[:1].upper() + corrected[1:]
    return corrected


def candidates(word: str, source: str, use_short_forms: bool) -> dict[str, str]:
    """Return {candidate: how it was found}."""
    lw = word.lower()
    found: dict[str, str] = {}
    if use_short_forms and lw in SHORT_FORMS:
        found[SHORT_FORMS[lw]] = "short form"
    sym = _symspell()
    keys = _ocr_variants(lw) if source == "ocr" else {lw}
    for key in keys:
        for s in sym.lookup(key, Verbosity.ALL, max_edit_distance=2, include_unknown=False):
            found.setdefault(s.term, "dictionary")
    found.pop(lw, None)
    return found


def correct_word(word: str, prev_word: str | None, next_word: str | None, source: str, mode: str = "source_aware",
                 weights: Weights = Weights()) -> dict | None:
    """Return the chosen correction with its evidence, or None if the word should stay as it is."""
    model_key = source if mode == "source_aware" else "uniform"
    model = MODELS.get(model_key, MODELS["digital"])
    use_short_forms = mode == "source_aware" and source == "digital"
    lw = word.lower()
    scored = []
    for cand, how in candidates(word, source if mode == "source_aware" else "digital", use_short_forms).items():
        dist = 0.3 if how == "short form" else weighted_distance(lw, cand, model)
        if dist > weights.max_distance:
            continue
        freq = log_prob(cand)
        ctx = context_pmi(prev_word, cand) + context_pmi(cand, next_word)
        score = -weights.distance * dist + weights.frequency * freq + weights.context * ctx
        scored.append({"candidate": cand, "how": how, "distance": round(dist, 2), "frequency": round(freq, 2),
                       "context": round(ctx, 2), "score": round(score, 2)})
    if not scored:
        return None
    scored.sort(key=lambda r: r["score"], reverse=True)
    best = scored[0]
    return {"original": word, "corrected": _match_case(word, best["candidate"]), "model": model.name,
            "reason": best["how"], "distance": best["distance"], "score": best["score"],
            "alternatives": [s["candidate"] for s in scored[1:4]], "evidence": scored[:4]}


def correct_text(text: str, source: str, flagged: list[str] | None = None, mode: str = "source_aware",
                 weights: Weights = Weights()) -> tuple[str, list[dict]]:
    """Correct the flagged words in one response. If `flagged` is None, EDA's word rules are applied here."""
    from collections import Counter

    from .eda import flag_words

    matches = list(TOKEN.finditer(text or ""))
    words = [m.group() for m in matches]
    if flagged is None:
        flagged = flag_words(text or "", Counter(), domain_threshold=10**9)
    targets = {w.lower() for w in flagged}
    out, last, corrections, prev = [], 0, [], None
    for idx, m in enumerate(matches):
        w = m.group()
        out.append(text[last:m.start()])
        replacement = w
        if w.lower() in targets:
            nxt = words[idx + 1] if idx + 1 < len(words) else None
            fix = correct_word(w, prev, nxt, source, mode, weights)
            if fix:
                replacement = fix["corrected"]
                corrections.append(fix)
        out.append(replacement)
        prev = replacement
        last = m.end()
    out.append((text or "")[last:])
    return "".join(out), corrections


def correct_df(df: pd.DataFrame, mode: str = "source_aware", weights: Weights = Weights()) -> pd.DataFrame:
    """Add corrected_text, corrections and n_corrections columns (needs EDA's flagged_words column)."""
    df = df.copy()
    results = [correct_text(row.text, row.source, row.flagged_words if "flagged_words" in df else None, mode, weights)
               for row in df.itertuples()]
    df["corrected_text"] = [r[0] for r in results]
    df["corrections"] = [r[1] for r in results]
    df["n_corrections"] = df["corrections"].apply(len)
    return df
