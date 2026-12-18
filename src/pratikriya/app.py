"""Pratikriya 2.0 - feedback analysis with source-aware error correction.

Run with:  pratikriya            (after pip install)
      or:  streamlit run src/pratikriya/app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make "import pratikriya" work when this file is run straight from the source folder (not installed).
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pratikriya import __version__  # noqa: E402
from pratikriya.modules import correct, dashboard, eda, ingest, pipeline, sentiment, topics  # noqa: E402

st.set_page_config(page_title="Pratikriya 2.0 - Feedback Analysis", page_icon="📝", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
EMOJI = {"positive": "😃", "neutral": "😐", "negative": "😠"}
METHOD_NAMES = {"vader": "VADER", "textblob": "TextBlob", "transformer": "Transformer (RoBERTa)"}


# ---------------------------------------------------------------- shared state and helpers
ASSET_DIRS = [Path.cwd() / "assets", Path.home() / ".pratikriya" / "assets", Path(HERE) / "assets"]


def find_asset(name: str) -> str | None:
    """Image <name>.png/.jpg/.jpeg from ./assets, then ~/.pratikriya/assets, then the built-in assets."""
    for folder in ASSET_DIRS:
        for ext in ("png", "jpg", "jpeg"):
            path = folder / f"{name}.{ext}"
            if path.exists():
                return str(path)
    return None


def init_state():
    st.session_state.setdefault("results", None)
    st.session_state.setdefault("topic_keywords", {k: list(v) for k, v in topics.SEED_TOPICS.items()})


@st.cache_resource(show_spinner="Loading the dictionary ...")
def warm_up():
    correct._symspell()  # load once per server, not on every rerun
    return True


@st.cache_resource(show_spinner="Loading the transformer model (first time downloads ~500 MB) ...")
def _load_transformer():
    sentiment._transformer()  # raises on failure; failures are not cached, so the next try starts fresh
    return True


def check_transformer() -> tuple[bool, str]:
    try:
        _load_transformer()
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def use_transformer_setting() -> bool:
    wanted = st.sidebar.toggle("Use transformer sentiment model", value=False,
                               help="Adds a RoBERTa model alongside VADER and TextBlob. Slower; needs internet the first time.")
    if not wanted:
        return False
    ok, err = check_transformer()
    if not ok:
        st.sidebar.warning("Transformer model could not be loaded, so the app continues with VADER and TextBlob. "
                           "The model is downloaded from huggingface.co the first time: check that this computer "
                           "can reach that site, then switch the toggle off and on to retry.")
        with st.sidebar.expander("Error details"):
            st.code(err[:1500])
    return ok


def highlight_corrections(text: str, corrections: list[dict]) -> str:
    """Markdown with each corrected word shown as ~~wrong~~ **right**."""
    out = text
    for c in sorted(corrections, key=lambda c: -len(c["original"])):
        out = out.replace(c["original"], f"~~{c['original']}~~ **{c['corrected']}**", 1)
    return out


# ---------------------------------------------------------------- page 1: single comment
def page_single(use_tf: bool):
    st.header("Analyse a comment")
    with st.form("single"):
        text = st.text_area("Enter one feedback comment", "The teachng is gud but the pace is too fst")
        source = st.radio("Where did this text come from?", ["digital", "ocr"], horizontal=True,
                          format_func=lambda s: "Typed (digital form)" if s == "digital" else "Scanned form (OCR)")
        go = st.form_submit_button("Analyse")
    if not go:
        return
    df = pipeline.run(ingest.from_text(text, source), use_transformer=use_tf)
    row = df.iloc[0]

    st.subheader("1. Correction")
    if row["corrections"]:
        st.markdown(highlight_corrections(row["text"], row["corrections"]))
        st.success(f"Corrected text: {row['corrected_text']}")
        with st.expander("Why these corrections? (candidates and scores)"):
            for c in row["corrections"]:
                st.write(f"**{c['original']} → {c['corrected']}**  (error model: {c['model']}, found by: {c['reason']})")
                st.dataframe(pd.DataFrame(c["evidence"]), hide_index=True, width="stretch")
    else:
        st.info("No spelling errors detected.")

    st.subheader("2. Sentiment before and after correction")
    cols = st.columns(len(sentiment.methods_in(df)))
    for col, m in zip(cols, sentiment.methods_in(df)):
        with col:
            raw, fixed = row[f"{m}_raw_label"], row[f"{m}_corrected_label"]
            st.metric(METHOD_NAMES[m], f"{fixed} {EMOJI[fixed]}",
                      delta=None if raw == fixed else f"was {raw} before correction", delta_color="off")
            st.caption(f"score: {row[f'{m}_raw_score']:+.3f} → {row[f'{m}_corrected_score']:+.3f}")
    with st.expander("What do the scores mean?"):
        st.info("VADER compound score: -1 (most negative) to +1 (most positive); above +0.05 is positive, below -0.05 negative.")
        st.info("TextBlob polarity: -1.0 to +1.0. Subjectivity (not shown above): 0.0 = factual, 1.0 = personal opinion.")
        st.info("Transformer: a RoBERTa model trained on social-media text predicts positive / neutral / negative.")

    if row["topics"]:
        st.subheader("3. Topics")
        st.write(", ".join(row["topics"]))


# ---------------------------------------------------------------- page 2: upload
def page_upload(use_tf: bool):
    st.header("Upload feedback")
    tab_csv, tab_scan = st.tabs(["CSV / Google Forms export", "Scanned forms (OCR)"])

    with tab_csv:
        use_sample = st.checkbox("Use the built-in sample file", value=False)
        file = os.path.join(HERE, "data", "samples", "test_feedback_120.csv") if use_sample else st.file_uploader("CSV file", type="csv")
        if file:
            raw = pd.read_csv(file)
            st.dataframe(raw.head(), width="stretch")
            cols = list(raw.columns)
            not_text = ("name", "roll", "email", "prn", "timestamp", "date", "course", "source", "id")
            guess_text = [c for c in cols if pd.api.types.is_string_dtype(raw[c]) and raw[c].astype(str).str.len().mean() > 15
                          and not any(k in c.lower() for k in not_text)]
            text_cols = st.multiselect("Columns that contain feedback text (one per question)", cols, default=guess_text)
            c1, c2 = st.columns(2)
            source_col = c1.selectbox("Column with the source (ocr/digital), if any", ["(none)"] + cols,
                                      index=(cols.index("source") + 1) if "source" in cols else 0)
            default_source = c1.radio("Source for all rows (if no source column)", ["digital", "ocr"], horizontal=True)
            course_col = c2.selectbox("Course column, if any", ["(none)"] + cols,
                                      index=(cols.index("course") + 1) if "course" in cols else 0)
            id_cols = c2.multiselect("Columns that identify students (will be replaced by codes)", cols,
                                     default=[c for c in cols if any(k in c.lower() for k in ("name", "roll", "email", "prn"))])
            roster = st.text_area("Names to hide inside the comments (optional, one per line)")
            if st.button("Run analysis", type="primary", disabled=not text_cols):
                with st.spinner("Detecting errors, correcting, analysing sentiment and topics ..."):
                    df = ingest.from_csv(raw, text_cols,
                                         source_column=None if source_col == "(none)" else source_col,
                                         default_source=default_source,
                                         course_column=None if course_col == "(none)" else course_col,
                                         keep_columns=id_cols)
                    st.session_state.results = pipeline.run(df, id_columns=id_cols, roster_names=roster.splitlines(),
                                                            use_transformer=use_tf,
                                                            topic_keywords=st.session_state.topic_keywords)

    with tab_scan:
        if not ingest.tesseract_available():
            st.warning("Tesseract OCR is not installed on this server, so scanned forms cannot be read here.")
        images = st.file_uploader("Scanned forms or photos (one form per image)", type=["png", "jpg", "jpeg", "tif", "tiff"],
                                  accept_multiple_files=True)
        course = st.text_input("Course name for these forms (optional)")
        roster2 = st.text_area("Names to hide inside the comments (optional, one per line)", key="roster_ocr")
        if images and st.button("Read forms and run analysis", type="primary", disabled=not ingest.tesseract_available()):
            with st.spinner("Reading forms with OCR ..."):
                df = ingest.from_images([(f.name, f.getvalue()) for f in images], course=course or None)
            st.dataframe(df[["question", "text", "ocr_confidence"]].rename(columns={"question": "file"}), width="stretch")
            with st.spinner("Analysing ..."):
                st.session_state.results = pipeline.run(df, roster_names=roster2.splitlines(), use_transformer=use_tf,
                                                        topic_keywords=st.session_state.topic_keywords)

    res = st.session_state.results
    if res is not None:
        st.divider()
        st.subheader(f"Results: {len(res)} responses, {int(res['n_corrections'].sum())} corrections")
        m = sentiment.methods_in(res)[-1]
        show = ["response_id", "course", "source", "text", "corrected_text", f"{m}_raw_label", f"{m}_corrected_label", "topics"]
        st.dataframe(res[show], width="stretch", hide_index=True)
        st.download_button("Download all results (CSV)", pipeline.export_table(res).to_csv(index=False).encode("utf-8"),
                           "pratikriya_results.csv", "text/csv")
        st.caption("Next: see the EDA report and the Dashboard pages.")


# ---------------------------------------------------------------- page 3: EDA
def page_eda():
    st.header("EDA report")
    res = st.session_state.results
    if res is None:
        st.info("Upload and analyse feedback first (Upload feedback page).")
        return
    s = eda.eda_summary(res)
    c = st.columns(5)
    c[0].metric("Responses", s["responses"])
    c[1].metric("With flagged words", s["responses_with_flags"])
    c[2].metric("Possible junk", s["junk"])
    c[3].metric("Duplicates", s["duplicates"])
    c[4].metric("Length outliers", s["length_outliers"])
    st.caption(f"Responses by source: {', '.join(f'{k} {v}' for k, v in s['by_source'].items())} · average length {s['mean_words']:.1f} words")

    if s["top_flagged"]:
        st.subheader("Most frequent flagged words")
        st.bar_chart(pd.DataFrame(s["top_flagged"], columns=["word", "count"]).set_index("word"))
    st.subheader("Flagged words by source")
    by_src = res.groupby("source")["n_flagged"].agg(["sum", "mean"]).rename(columns={"sum": "flagged words", "mean": "per response"})
    st.dataframe(by_src.round(2), width="stretch")

    st.subheader("Responses needing attention")
    issues = res[(res["n_flagged"] > 0) | res["junk"] | res["duplicate_of"].notna() | (res["length_flag"] != "")]
    st.dataframe(issues[["response_id", "source", "text", "flagged_words", "junk", "duplicate_of", "length_flag"]],
                 width="stretch", hide_index=True)
    st.caption("EDA only flags problems. Flagged words are then corrected on the Upload page's results; "
               "junk answers and duplicates are reported, not deleted.")


# ---------------------------------------------------------------- page 4: dashboard
def page_dashboard():
    st.header("Dashboard")
    res = st.session_state.results
    if res is None:
        st.info("Upload and analyse feedback first (Upload feedback page).")
        return
    methods = sentiment.methods_in(res)
    c1, c2 = st.columns(2)
    method = c1.selectbox("Sentiment method", methods, index=len(methods) - 1, format_func=METHOD_NAMES.get)
    courses = ["All courses"] + sorted(res["course"].dropna().unique().tolist())
    course = c2.selectbox("Course", courses)
    view = res if course == "All courses" else res[res["course"] == course]
    label_col = f"{method}_corrected_label"

    k = st.columns(4)
    k[0].metric("Comments", len(view))
    k[1].metric("Words corrected", int(view["n_corrections"].sum()))
    k[2].metric("Sentiment changed by correction", int(view[f"{method}_changed"].sum()))
    k[3].metric("Negative after correction", f"{(view[label_col] == 'negative').mean():.0%}")

    st.subheader("Topics ranked by share of negative comments")
    table = topics.topic_table(view, label_col)
    if table.empty:
        st.info("No comments matched any topic. Edit the topic keywords below.")
    else:
        st.altair_chart(dashboard.topic_ranking(table), width="stretch")
        st.altair_chart(dashboard.sentiment_mix_by_topic(view, label_col), width="stretch")

    st.subheader("Effect of correction on sentiment")
    st.altair_chart(dashboard.sentiment_before_after(view, method), width="stretch")
    changed = dashboard.changed_labels(view, method)
    if len(changed):
        st.dataframe(changed, width="stretch", hide_index=True)

    neg = view.loc[view[label_col] == "negative", "corrected_text"]
    img = dashboard.word_cloud_image(neg)
    if img is not None:
        st.subheader("Words in negative comments")
        st.image(img, width="stretch")

    with st.expander("Edit topic keywords and review suggested new keywords"):
        st.caption("One topic per line: Topic name: keyword, keyword, ...  Changes apply when you re-run the analysis.")
        text = "\n".join(f"{k}: {', '.join(v)}" for k, v in st.session_state.topic_keywords.items())
        edited = st.text_area("Topic keywords", text, height=260)
        suggestions = topics.suggest_expansions(res, st.session_state.topic_keywords)
        chosen = {}
        for name, items in suggestions.items():
            if items:
                chosen[name] = st.multiselect(f"Suggested for '{name}'", [w for w, _, _ in items], key=f"sg_{name}",
                                              help="Words that appear with this topic's keywords more often than chance.")
        if st.button("Apply keywords and re-run topics"):
            new = {}
            for line in edited.splitlines():
                if ":" in line:
                    name, kws = line.split(":", 1)
                    new[name.strip()] = [k.strip() for k in kws.split(",") if k.strip()]
            for name, words in chosen.items():
                new.setdefault(name, []).extend(w for w in words if w not in new.get(name, []))
            st.session_state.topic_keywords = new
            st.session_state.results = topics.assign_topics(res, new)
            st.rerun()


# ---------------------------------------------------------------- page 5: about
def page_about():
    st.header("About Pratikriya")
    st.markdown("""
**Pratikriya** (प्रतिक्रिया, "response/feedback") analyses student feedback.
Version 2.0 adds a pipeline that cleans feedback *before* analysing it:

1. **Ingest** typed comments, CSV/Google Forms exports, or scanned forms (OCR), tagging each response with its **source**.
2. **Anonymise** names, roll numbers, emails and phone numbers.
3. **EDA** flags likely errors (unknown words that are rare in the dataset), junk answers, duplicates and length outliers.
4. **Source-aware correction** chooses candidates by weighted edit distance (a different error model for OCR and for
   typed text), word frequency and context.
5. **Sentiment** with VADER, TextBlob and an optional transformer model, on both raw and corrected text.
6. **Topics and dashboard** rank topics by their share of negative comments.

Why correction matters: lexicon-based tools score misspelled words as neutral, so *"teachng is gud"* is rated
neutral while *"teaching is good"* is positive.
""")
    st.subheader("Creator")
    col, _ = st.columns([1, 3])
    with col:
        photo = find_asset("ashish")
        if photo:
            st.image(photo, caption="Dr. Ashish Katyal", width="stretch")
        else:
            st.write("Dr. Ashish Katyal")
    st.caption("Open-source software. See LICENSE in the repository.")


# ---------------------------------------------------------------- main
def main():
    init_state()
    warm_up()
    banner = find_asset("banner")
    if banner:
        st.image(banner, width="stretch")
    st.sidebar.title("Pratikriya 2.0")
    st.sidebar.caption(f"version {__version__} · runs locally, offline")
    page = st.sidebar.radio("Menu", ["Analyse a comment", "Upload feedback", "EDA report", "Dashboard", "About"])
    use_tf = use_transformer_setting()
    {"Analyse a comment": lambda: page_single(use_tf), "Upload feedback": lambda: page_upload(use_tf),
     "EDA report": page_eda, "Dashboard": page_dashboard, "About": page_about}[page]()


if __name__ == "__main__":
    main()
