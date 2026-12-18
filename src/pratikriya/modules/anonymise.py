"""Remove personal identifiers before analysis.

- Identifier columns (name, roll number, email ...) are replaced with codes S0001, S0002 ...
- Inside the feedback text, emails, phone numbers, roll/PRN-like codes and names from an
  optional roster are replaced with placeholders.

The code-to-identity mapping is never written to disk.
"""
from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
# Roll / PRN numbers: a token with at least 5 digits, optionally mixed with letters (e.g. 22CS10234, 2021000123)
ROLL = re.compile(r"\b(?=[A-Za-z0-9]*\d{5,})[A-Za-z0-9]{5,}\b")


def code_columns(df: pd.DataFrame, columns: Iterable[str], prefix: str = "S") -> pd.DataFrame:
    """Replace each identifier column with consistent codes; the original values are dropped."""
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            continue
        mapping = {v: f"{prefix}{i + 1:04d}" for i, v in enumerate(pd.unique(df[col].dropna()))}
        df[col] = df[col].map(mapping)
    return df


def scrub_text(text: str, roster_names: Iterable[str] = ()) -> str:
    """Replace identifiers inside free text with placeholders."""
    if not text:
        return text
    text = EMAIL.sub("[EMAIL]", text)
    text = PHONE.sub("[PHONE]", text)
    text = ROLL.sub("[ID]", text)
    for name in sorted({n.strip() for n in roster_names if n and n.strip()}, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(name)}\b", "[NAME]", text, flags=re.IGNORECASE)
    return text


def anonymise(df: pd.DataFrame, id_columns: Iterable[str] = (), roster_names: Iterable[str] = ()) -> pd.DataFrame:
    roster_names = list(roster_names)
    df = code_columns(df, id_columns)
    df["text"] = df["text"].apply(lambda t: scrub_text(t, roster_names))
    return df
