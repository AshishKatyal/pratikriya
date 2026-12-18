"""Exploratory data analysis: flag likely errors before correction.

EDA does not correct anything. It finds:
  * word-level problems   - words not in the dictionary (out-of-vocabulary, OOV), excluding
                            words that many respondents use (likely course jargon, not typos)
  * response-level issues - unusually short or long answers, exact/near duplicates, junk answers
"""
from __future__ import annotations

from collections import Counter

import pandas as pd

from .lexicon import SAFE_TOKENS, SHORT_FORMS, is_known, tokenize

JUNK_ANSWERS = {"na", "n/a", "nil", "none", "no", "nothing", "-", ".", "..", "...", "ok", "okay", "nope", "xyz", "abc"}


def dataset_vocabulary(texts: pd.Series) -> Counter:
    """How many responses use each word (document frequency)."""
    df_counts: Counter = Counter()
    for t in texts:
        df_counts.update({w.lower() for w in tokenize(t)})
    return df_counts


def flag_words(text: str, doc_freq: Counter, domain_threshold: int) -> list[str]:
    """Words that look like errors: unknown to the dictionary and not common in this dataset."""
    flagged = []
    for w in tokenize(text):
        lw = w.lower()
        if lw in SAFE_TOKENS or lw.isdigit():
            continue
        if w.isupper() and 2 <= len(w) <= 5:  # acronyms such as BI, OCR, DBMS, or [EMAIL] placeholders
            continue
        if any(c.isupper() and c != "I" for c in w[1:]):  # product/tool names such as OpenCV, PowerBI
            continue                                       # (an inner capital I is usually OCR for l)
        if lw in SHORT_FORMS:
            flagged.append(w)
        elif not is_known(lw) and doc_freq.get(lw, 0) < domain_threshold:
            flagged.append(w)
    return flagged


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def run_eda(df: pd.DataFrame, domain_threshold: int | None = None, near_dup: float = 0.9, max_pairs: int = 3000) -> pd.DataFrame:
    """Add EDA columns to the standard table.

    domain_threshold: a word unknown to the dictionary but used by at least this many responses is treated
    as course vocabulary, not a typo. Default: 3, or 2% of responses, whichever is larger.
    """
    df = df.copy()
    n = len(df)
    if domain_threshold is None:
        domain_threshold = max(3, int(0.02 * n))
    doc_freq = dataset_vocabulary(df["text"])

    df["word_count"] = df["text"].apply(lambda t: len(tokenize(t)))
    df["flagged_words"] = df["text"].apply(lambda t: flag_words(t, doc_freq, domain_threshold))
    df["n_flagged"] = df["flagged_words"].apply(len)

    # Length outliers (interquartile range rule); needs enough responses to be meaningful
    df["length_flag"] = ""
    if n >= 10:
        q1, q3 = df["word_count"].quantile([0.25, 0.75])
        iqr = q3 - q1
        df.loc[df["word_count"] > q3 + 1.5 * iqr, "length_flag"] = "unusually long"
        df.loc[(df["word_count"] < max(1, q1 - 1.5 * iqr)), "length_flag"] = "unusually short"

    # Junk answers
    norm = df["text"].str.lower().str.strip()
    alpha_ratio = df["text"].apply(lambda t: sum(c.isalpha() for c in t) / max(1, len(t)))
    repeated_char = norm.apply(lambda t: len(t) >= 3 and len(set(t)) == 1)
    df["junk"] = norm.isin(JUNK_ANSWERS) | (alpha_ratio < 0.5) | repeated_char

    # Exact and near duplicates (within the same question, when known)
    df["duplicate_of"] = None
    key = norm.str.replace(r"[^a-z0-9 ]", "", regex=True).str.split().str.join(" ")
    first_seen: dict = {}
    for idx, k in key.items():
        if len(k.split()) < 4:  # short answers such as "good" or "nothing" repeat naturally
            continue
        group = (df.at[idx, "course"], df.at[idx, "question"], k)
        if group in first_seen:
            df.at[idx, "duplicate_of"] = df.at[first_seen[group], "response_id"]
        else:
            first_seen[group] = idx
    if n <= max_pairs:
        token_sets = [set(k.split()) for k in key]
        for i in range(n):
            if df.at[i, "duplicate_of"] or len(token_sets[i]) < 4:
                continue
            for j in range(i):
                if (df.at[j, "question"], df.at[j, "course"]) == (df.at[i, "question"], df.at[i, "course"]) and _jaccard(token_sets[i], token_sets[j]) >= near_dup:
                    df.at[i, "duplicate_of"] = df.at[j, "response_id"]
                    break
    return df


def eda_summary(df: pd.DataFrame) -> dict:
    """Numbers for the EDA report page."""
    flagged = Counter(w.lower() for ws in df["flagged_words"] for w in ws)
    return {
        "responses": len(df),
        "by_source": df["source"].value_counts().to_dict(),
        "responses_with_flags": int((df["n_flagged"] > 0).sum()),
        "flagged_words_total": int(df["n_flagged"].sum()),
        "junk": int(df["junk"].sum()),
        "duplicates": int(df["duplicate_of"].notna().sum()),
        "length_outliers": int((df["length_flag"] != "").sum()),
        "top_flagged": flagged.most_common(20),
        "mean_words": float(df["word_count"].mean()) if len(df) else 0.0,
    }
