"""Ingest feedback from typed text, CSV files or scanned forms, and tag each response with its source.

Every input is converted to one standard table with these columns:
    response_id, course, question, text, source, ocr_confidence

source is either "ocr" (scanned handwritten/printed forms) or "digital" (typed: Google Forms, CSV, etc.).
"""
from __future__ import annotations

import io
import shutil
from typing import Iterable

import pandas as pd

SOURCES = ("digital", "ocr")
STANDARD_COLUMNS = ["response_id", "course", "question", "text", "source", "ocr_confidence"]


def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    for col in STANDARD_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["source"] = df["source"].fillna("digital").astype(str).str.lower().str.strip()
    df.loc[~df["source"].isin(SOURCES), "source"] = "digital"
    df["response_id"] = [f"R{i + 1:05d}" for i in range(len(df))]
    return df[STANDARD_COLUMNS + [c for c in df.columns if c not in STANDARD_COLUMNS]].reset_index(drop=True)


def from_text(text: str, source: str = "digital", course: str | None = None) -> pd.DataFrame:
    """One typed comment -> standard table with a single row."""
    return _standardise(pd.DataFrame([{"text": text, "source": source, "course": course}]))


def from_csv(
    file,
    text_columns: Iterable[str],
    source_column: str | None = None,
    default_source: str = "digital",
    course_column: str | None = None,
    keep_columns: Iterable[str] = (),
) -> pd.DataFrame:
    """Read a CSV (for example a Google Forms export).

    If several text columns are chosen (one per question, as in Google Forms), the table is
    reshaped so that each answer becomes its own row and the column name becomes `question`.
    """
    raw = pd.read_csv(file) if not isinstance(file, pd.DataFrame) else file.copy()
    text_columns = list(text_columns)
    missing = [c for c in text_columns if c not in raw.columns]
    if missing:
        raise ValueError(f"Columns not found in the file: {missing}")

    id_cols = [c for c in [source_column, course_column, *keep_columns] if c]
    long = raw.melt(id_vars=id_cols, value_vars=text_columns, var_name="question", value_name="text")
    long = long[long["text"].notna() & (long["text"].astype(str).str.strip() != "")]

    long["source"] = long[source_column] if source_column else default_source
    if course_column:
        long["course"] = long[course_column]
    return _standardise(long)


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def ocr_image(image_bytes: bytes) -> tuple[str, float | None]:
    """Run Tesseract OCR on one image. Returns (text, mean word confidence 0-100)."""
    import pytesseract
    from PIL import Image, ImageOps

    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("L")  # fix phone-photo rotation, greyscale
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    words, confs, lines, last_key = [], [], [], None
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        if last_key is not None and key != last_key:
            lines.append(" ".join(words))
            words = []
        words.append(word)
        last_key = key
        conf = float(data["conf"][i])
        if conf >= 0:
            confs.append(conf)
    if words:
        lines.append(" ".join(words))
    text = " ".join(lines)
    return text, (sum(confs) / len(confs) if confs else None)


def from_images(files: Iterable[tuple[str, bytes]], course: str | None = None) -> pd.DataFrame:
    """Scanned forms -> one response per image, tagged source='ocr'.

    `files` is an iterable of (file_name, image_bytes).
    """
    if not tesseract_available():
        raise RuntimeError("Tesseract OCR is not installed on this machine.")
    rows = []
    for name, content in files:
        text, conf = ocr_image(content)
        rows.append({"text": text, "source": "ocr", "course": course, "question": name, "ocr_confidence": conf})
    return _standardise(pd.DataFrame(rows))
