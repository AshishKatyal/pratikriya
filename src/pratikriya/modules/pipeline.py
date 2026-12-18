"""Run the full Pratikriya pipeline on a standard feedback table."""
from __future__ import annotations

import pandas as pd

from . import anonymise, correct, eda, sentiment, topics


def run(df: pd.DataFrame, id_columns=(), roster_names=(), use_transformer: bool = False,
        topic_keywords: dict | None = None, mode: str = "source_aware") -> pd.DataFrame:
    df = anonymise.anonymise(df, id_columns=id_columns, roster_names=roster_names)
    df = eda.run_eda(df)
    df = correct.correct_df(df, mode=mode)
    df = sentiment.analyse_df(df, use_transformer=use_transformer)
    df = topics.assign_topics(df, topic_keywords or topics.SEED_TOPICS)
    return df


def export_table(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten list/dict columns so the results can be saved as CSV."""
    out = df.copy()
    out["flagged_words"] = out["flagged_words"].apply(lambda ws: ", ".join(ws))
    out["corrections"] = out["corrections"].apply(lambda cs: "; ".join(f"{c['original']}->{c['corrected']}" for c in cs))
    out["topics"] = out["topics"].apply(lambda ts: ", ".join(ts))
    return out
