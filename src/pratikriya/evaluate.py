"""Evaluate source-aware correction against a uniform baseline using simulated errors.

Clean feedback sentences are corrupted in two ways:
  * OCR-style   : look-alike characters (l->1, o->0, m->rn, d->cl, w->vv, i->l ...)
  * typing-style: neighbouring keys, dropped vowels, doubled/missing doubled letters, swapped letters, short forms
Each noisy sentence is then corrected with
  * source_aware : the error model that matches its real source  (the proposed method)
  * uniform      : plain edit distance, no short forms             (baseline)
  * mismatched   : the error model of the OTHER source             (shows the source tag matters)

Because the clean text is known, accuracy can be measured exactly - no human labelling and no student data needed.

Usage:
    pratikriya evaluate                                                   # built-in synthetic sample
    pratikriya evaluate --input my_clean.csv --text-column comment --rate 0.3 --repeats 5
"""
from __future__ import annotations

import argparse
import os
import random

import pandas as pd

from pratikriya.modules.correct import KEY_NEIGHBOURS, correct_text  # noqa: E402
from pratikriya.modules.lexicon import SHORT_FORMS, tokenize  # noqa: E402
from pratikriya.modules.sentiment import vader  # noqa: E402

REVERSE_SHORT = {}
for short, full in SHORT_FORMS.items():
    if len(short) > 1:
        REVERSE_SHORT.setdefault(full, short)

OCR_SWAPS = [("m", "rn"), ("d", "cl"), ("w", "vv"), ("l", "1"), ("l", "I"), ("i", "l"), ("o", "0"), ("e", "c"),
             ("s", "5"), ("u", "v"), ("h", "li"), ("n", "ri")]


def ocr_noise(word: str, rng: random.Random) -> str:
    options = [(a, b) for a, b in OCR_SWAPS if a in word]
    if not options:
        return word
    a, b = rng.choice(options)
    positions = [i for i in range(len(word)) if word.startswith(a, i)]
    i = rng.choice(positions)
    return word[:i] + b + word[i + len(a):]


def typing_noise(word: str, rng: random.Random) -> str:
    lw = word.lower()
    if lw in REVERSE_SHORT and rng.random() < 0.5:
        return REVERSE_SHORT[lw]
    ops = ["adjacent", "drop_vowel", "double", "transpose", "undouble"]
    for _ in range(5):
        op = rng.choice(ops)
        i = rng.randrange(len(word))
        if op == "adjacent" and word[i] in KEY_NEIGHBOURS:
            return word[:i] + rng.choice(sorted(KEY_NEIGHBOURS[word[i]])) + word[i + 1:]
        if op == "drop_vowel":
            vowels = [j for j, c in enumerate(word) if c in "aeiou" and j > 0]
            if vowels:
                j = rng.choice(vowels)
                return word[:j] + word[j + 1:]
        if op == "double" and word[i].isalpha():
            return word[:i] + word[i] + word[i:]
        if op == "transpose" and 0 < i < len(word) - 1 and word[i] != word[i + 1]:
            return word[:i] + word[i + 1] + word[i] + word[i + 2:]
        if op == "undouble":
            doubles = [j for j in range(1, len(word)) if word[j] == word[j - 1]]
            if doubles:
                j = rng.choice(doubles)
                return word[:j] + word[j + 1:]
    return word


def corrupt(sentence: str, source: str, rate: float, rng: random.Random) -> str:
    words = sentence.split(" ")
    out = []
    for w in words:
        if len(w) >= 3 and w.isalpha() and rng.random() < rate:
            noisy = ocr_noise(w, rng) if source == "ocr" else typing_noise(w, rng)
            out.append(noisy)
        else:
            out.append(w)
    return " ".join(out)


def evaluate(clean: list[str], rate: float, repeats: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for rep in range(repeats):
        for sent in clean:
            for source in ("ocr", "digital"):
                noisy = corrupt(sent, source, rate, rng)
                other = "digital" if source == "ocr" else "ocr"
                outputs = {
                    "source_aware": correct_text(noisy, source, mode="source_aware")[0],
                    "uniform": correct_text(noisy, source, mode="uniform")[0],
                    "mismatched": correct_text(noisy, other, mode="source_aware")[0],
                }
                gold, obs = tokenize(sent), tokenize(noisy)
                clean_label = vader(sent)["label"]
                for method, fixed in outputs.items():
                    fix = tokenize(fixed)
                    if not (len(gold) == len(obs) == len(fix)):
                        continue  # tokenisation changed (rare); skip to keep word alignment exact
                    corrupted = [(g, f) for g, o, f in zip(gold, obs, fix) if g != o]
                    untouched = [(g, f) for g, o, f in zip(gold, obs, fix) if g == o]
                    rows.append({
                        "repeat": rep, "source": source, "method": method,
                        "errors": len(corrupted),
                        "fixed": sum(g.lower() == f.lower() for g, f in corrupted),
                        "clean_words": len(untouched),
                        "broken": sum(g.lower() != f.lower() for g, f in untouched),
                        "sentiment_ok_noisy": vader(noisy)["label"] == clean_label,
                        "sentiment_ok_fixed": vader(fixed)["label"] == clean_label,
                    })
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    g = results.groupby(["source", "method"])
    summary = pd.DataFrame({
        "errors": g["errors"].sum(),
        "correction_accuracy": g["fixed"].sum() / g["errors"].sum(),
        "false_correction_rate": g["broken"].sum() / g["clean_words"].sum(),
        "sentiment_agreement_noisy": g["sentiment_ok_noisy"].mean(),
        "sentiment_agreement_corrected": g["sentiment_ok_fixed"].mean(),
    }).round(3)
    order = {"source_aware": 0, "mismatched": 1, "uniform": 2}
    return summary.reset_index().sort_values(["source", "method"], key=lambda s: s.map(order) if s.name == "method" else s)


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(prog="pratikriya evaluate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default=os.path.join(here, "data", "samples", "clean_feedback.csv"))
    p.add_argument("--text-column", default="text")
    p.add_argument("--rate", type=float, default=0.25, help="share of eligible words to corrupt")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="pratikriya_evaluation.csv", help="where to save the summary table")
    args = p.parse_args(argv)

    clean = pd.read_csv(args.input)[args.text_column].dropna().astype(str).tolist()
    results = evaluate(clean, args.rate, args.repeats, args.seed)
    summary = summarise(results)
    summary.to_csv(args.out, index=False)
    print(f"{len(clean)} clean sentences x {args.repeats} repeats, corruption rate {args.rate}\n")
    print(summary.to_string(index=False))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
