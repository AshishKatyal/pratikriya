"""Charts for the dashboard page (Altair), plus an optional word cloud of negative comments."""
from __future__ import annotations

from collections import Counter

import altair as alt
import pandas as pd

from .lexicon import tokenize
from .topics import STOPWORDS

SENTIMENT_COLOURS = alt.Scale(domain=["positive", "neutral", "negative"], range=["#2e7d32", "#9e9e9e", "#c62828"])


def sentiment_before_after(df: pd.DataFrame, method: str) -> alt.Chart:
    """Grouped bars: how many comments are positive/neutral/negative before vs after correction."""
    rows = []
    for version in ("raw", "corrected"):
        counts = df[f"{method}_{version}_label"].value_counts()
        for label in ("positive", "neutral", "negative"):
            rows.append({"text": "Before correction" if version == "raw" else "After correction",
                         "sentiment": label, "comments": int(counts.get(label, 0))})
    data = pd.DataFrame(rows)
    return alt.Chart(data).mark_bar().encode(
        x=alt.X("sentiment:N", sort=["positive", "neutral", "negative"], title=None),
        xOffset=alt.XOffset("text:N", sort=["Before correction", "After correction"]),
        y=alt.Y("comments:Q", title="Comments"),
        color=alt.Color("text:N", title=None, scale=alt.Scale(range=["#bdbdbd", "#1565c0"])),
        tooltip=["text", "sentiment", "comments"],
    ).properties(height=300)


def topic_ranking(table: pd.DataFrame, course: str | None = None) -> alt.Chart:
    """Horizontal bars: topics ranked by their share of negative comments."""
    data = table if course in (None, "All courses") else table[table["course"] == course]
    data = data.groupby("topic", as_index=False)[["comments", "negative", "positive"]].sum()
    data["negative_share"] = data["negative"] / data["comments"]
    return alt.Chart(data).mark_bar(color="#c62828").encode(
        y=alt.Y("topic:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("negative_share:Q", title="Share of negative comments", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=["topic", "comments", "negative", "positive", alt.Tooltip("negative_share:Q", format=".0%")],
    ).properties(height=max(160, 32 * len(data)))


def sentiment_mix_by_topic(df: pd.DataFrame, label_col: str) -> alt.Chart:
    exploded = df.explode("topics").dropna(subset=["topics"])
    data = exploded.groupby(["topics", label_col]).size().reset_index(name="comments")
    return alt.Chart(data).mark_bar().encode(
        y=alt.Y("topics:N", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("comments:Q", stack="normalize", title="Share of comments", axis=alt.Axis(format="%")),
        color=alt.Color(f"{label_col}:N", title="Sentiment", scale=SENTIMENT_COLOURS),
        tooltip=["topics", label_col, "comments"],
    ).properties(height=max(160, 32 * data["topics"].nunique()))


def changed_labels(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Comments whose sentiment label changed after correction."""
    cols = ["response_id", "source", "text", "corrected_text", f"{method}_raw_label", f"{method}_corrected_label"]
    return df.loc[df[f"{method}_changed"], cols]


def word_cloud_image(texts: pd.Series):
    """PIL image of the most frequent words in the given texts, or None if wordcloud is not installed."""
    try:
        from wordcloud import WordCloud
    except ImportError:
        return None
    freq = Counter(w.lower() for t in texts for w in tokenize(t) if w.lower() not in STOPWORDS and len(w) > 2)
    if not freq:
        return None
    return WordCloud(width=800, height=360, background_color="white", colormap="Reds").generate_from_frequencies(freq).to_image()
