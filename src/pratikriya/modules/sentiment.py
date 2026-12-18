"""Sentiment analysis with three methods, run on both the raw and the corrected text.

  * VADER       - rule/lexicon based, designed for short informal text (as in Pratikriya 1.0)
  * TextBlob    - lexicon based polarity and subjectivity (as in Pratikriya 1.0)
  * Transformer - cardiffnlp/twitter-roberta-base-sentiment-latest, a RoBERTa model fine-tuned on
                  social-media text (optional; downloads about 500 MB on first use)

Running every method on raw AND corrected text shows directly how much correction changes the result.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

TRANSFORMER_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
LABELS = ("positive", "neutral", "negative")


@lru_cache(maxsize=1)
def _vader() -> SentimentIntensityAnalyzer:
    return SentimentIntensityAnalyzer()


def vader(text: str) -> dict:
    s = _vader().polarity_scores(text or "")
    c = s["compound"]
    label = "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"
    return {"score": c, "label": label, "pos": s["pos"], "neu": s["neu"], "neg": s["neg"]}


def textblob(text: str) -> dict:
    s = TextBlob(text or "").sentiment
    label = "positive" if s.polarity > 0 else "negative" if s.polarity < 0 else "neutral"
    return {"score": s.polarity, "label": label, "subjectivity": s.subjectivity}


@lru_cache(maxsize=1)
def _transformer():
    from transformers import pipeline  # imported lazily: heavy dependency

    return pipeline("sentiment-analysis", model=TRANSFORMER_MODEL, tokenizer=TRANSFORMER_MODEL, truncation=True)


def transformer_available() -> tuple[bool, str]:
    try:
        _transformer()
        return True, ""
    except Exception as exc:  # missing package, no internet, out of memory ...
        return False, f"{type(exc).__name__}: {exc}"


def transformer(texts: list[str]) -> list[dict]:
    clf = _transformer()
    out = clf([t if t else "." for t in texts], batch_size=16)
    results = []
    for r in out:
        label = r["label"].lower()
        signed = r["score"] if label == "positive" else -r["score"] if label == "negative" else 0.0
        results.append({"score": round(signed, 4), "label": label, "confidence": r["score"]})
    return results


def analyse_df(df: pd.DataFrame, use_transformer: bool = False) -> pd.DataFrame:
    """Add <method>_<raw|corrected>_label / _score columns."""
    df = df.copy()
    texts = {"raw": df["text"].tolist(), "corrected": df.get("corrected_text", df["text"]).tolist()}
    for version, items in texts.items():
        v = [vader(t) for t in items]
        b = [textblob(t) for t in items]
        df[f"vader_{version}_score"] = [r["score"] for r in v]
        df[f"vader_{version}_label"] = [r["label"] for r in v]
        df[f"textblob_{version}_score"] = [r["score"] for r in b]
        df[f"textblob_{version}_label"] = [r["label"] for r in b]
        df[f"textblob_{version}_subjectivity"] = [r["subjectivity"] for r in b]
        if use_transformer:
            t = transformer(items)
            df[f"transformer_{version}_score"] = [r["score"] for r in t]
            df[f"transformer_{version}_label"] = [r["label"] for r in t]
    methods = ["vader", "textblob"] + (["transformer"] if use_transformer else [])
    for m in methods:
        df[f"{m}_changed"] = df[f"{m}_raw_label"] != df[f"{m}_corrected_label"]
    return df


def methods_in(df: pd.DataFrame) -> list[str]:
    return [m for m in ("vader", "textblob", "transformer") if f"{m}_corrected_label" in df.columns]
