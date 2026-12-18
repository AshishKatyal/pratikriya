"""Link each comment to topics (teaching pace, notes, labs ...).

Hybrid approach:
  1. a starting (seed) list of keywords for each topic, editable in the app;
  2. the list is expanded from the data itself: words that often appear in the same comments as a topic's
     keywords are SUGGESTED as new keywords. The user approves suggestions before they are used.
Matching uses word stems, so "explain", "explained" and "explanation" all match.
"""
from __future__ import annotations

import math
from collections import Counter

import pandas as pd
from nltk.stem import PorterStemmer

from .lexicon import tokenize

_stem = PorterStemmer().stem

SEED_TOPICS: dict[str, list[str]] = {
    "Teaching pace": ["pace", "fast", "slow", "speed", "rush", "hurry", "quick"],
    "Explanation and clarity": ["explain", "explanation", "clear", "clarity", "understand", "concept", "doubt", "confusing"],
    "Notes and material": ["notes", "ppt", "slides", "material", "handout", "book", "reference"],
    "Labs and practicals": ["lab", "practical", "experiment", "hands", "system", "software", "tableau", "opencv"],
    "Assessment": ["exam", "test", "quiz", "assignment", "marks", "viva", "evaluation", "deadline", "pattern"],
    "Syllabus coverage": ["syllabus", "coverage", "portion", "completed", "incomplete", "curriculum"],
    "Faculty rapport": ["supportive", "approachable", "friendly", "rude", "polite", "behaviour", "behavior", "helpful", "patient"],
    "Examples and real-world relevance": ["example", "real", "industry", "application", "practice", "case"],
    "Infrastructure": ["classroom", "projector", "wifi", "internet", "fan", "bench", "crash", "lights"],
}

STOPWORDS = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her here
hers him his how i if in into is it its itself just me more most my no nor not now of off on once only or other our
out over own same she should so some such than that the their them then there these they this those through to too
under until up very was we were what when where which while who whom why will with would you your yours sir mam maam
also get got much many really well good bad nice class classes course subject teacher lecture lectures often please
need needed sometimes always never give given make made like liked one thing things lot lots should must""".split())


def _stems(text: str) -> set[str]:
    return {_stem(w.lower()) for w in tokenize(text) if w.lower() not in STOPWORDS and len(w) > 1}


def compile_topics(topics: dict[str, list[str]]) -> dict[str, set[str]]:
    return {name: {_stem(k.lower()) for k in kws} for name, kws in topics.items()}


def assign_topics(df: pd.DataFrame, topics: dict[str, list[str]] = SEED_TOPICS, text_col: str = "corrected_text") -> pd.DataFrame:
    df = df.copy()
    col = text_col if text_col in df.columns else "text"
    compiled = compile_topics(topics)
    df["topics"] = df[col].apply(lambda t: [name for name, keys in compiled.items() if _stems(t) & keys])
    return df


def suggest_expansions(df: pd.DataFrame, topics: dict[str, list[str]] = SEED_TOPICS, text_col: str = "corrected_text",
                       min_count: int = 2, top_k: int = 5) -> dict[str, list[tuple[str, float, int]]]:
    """Suggest new keywords per topic: words that co-occur with the topic's keywords more than chance (PMI)."""
    col = text_col if text_col in df.columns else "text"
    docs = [_stems(t) for t in df[col]]
    surface: dict[str, Counter] = {}
    for t in df[col]:  # remember a readable word for each stem
        for w in tokenize(t):
            surface.setdefault(_stem(w.lower()), Counter())[w.lower()] += 1
    n = len(docs)
    word_df = Counter(s for d in docs for s in d)
    compiled = compile_topics(topics)
    all_keys = set().union(*compiled.values()) if compiled else set()
    out: dict[str, list[tuple[str, float, int]]] = {}
    for name, keys in compiled.items():
        topic_docs = [d for d in docs if d & keys]
        if not topic_docs:
            continue
        co = Counter(s for d in topic_docs for s in d if s not in all_keys)
        scored = []
        for s, c in co.items():
            if c < min_count:
                continue
            pmi = math.log2((c / n) / ((len(topic_docs) / n) * (word_df[s] / n)))
            if pmi > 0:
                word = surface.get(s, Counter({s: 1})).most_common(1)[0][0]
                scored.append((word, round(pmi, 2), c))
        out[name] = sorted(scored, key=lambda x: (x[1], x[2]), reverse=True)[:top_k]
    return out


def topic_table(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Per topic (and course): number of comments and share that are negative/positive."""
    exploded = df.explode("topics").dropna(subset=["topics"])
    if exploded.empty:
        return pd.DataFrame(columns=["course", "topic", "comments", "negative", "positive", "negative_share", "positive_share"])
    exploded["course"] = exploded["course"].fillna("All")
    g = exploded.groupby(["course", "topics"])
    table = pd.DataFrame({
        "comments": g.size(),
        "negative": g[label_col].apply(lambda s: (s == "negative").sum()),
        "positive": g[label_col].apply(lambda s: (s == "positive").sum()),
    }).reset_index().rename(columns={"topics": "topic"})
    table["negative_share"] = (table["negative"] / table["comments"]).round(3)
    table["positive_share"] = (table["positive"] / table["comments"]).round(3)
    return table.sort_values(["course", "negative_share", "comments"], ascending=[True, False, False])
