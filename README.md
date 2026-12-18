# Pratikriya 2.0: feedback analysis with source-aware error correction

**Pratikriya** (प्रतिक्रिया, "feedback") analyses student feedback. Version 2.0 cleans the feedback **before** analysing it,
because sentiment tools silently mis-score misspelled text:

| Feedback | VADER | TextBlob |
|---|---|---|
| The teaching is good and notes are helpful | +0.69 (positive) | +0.70 (positive) |
| The teachng is gud and notes are helpfull | 0.00 (neutral) | 0.00 (neutral) |

## What it does

```
Typed text / CSV / Google Forms ─┐
                                 ├─► source tag ─► anonymise ─► EDA flags ─► source-aware ─► sentiment ─► topics ─► dashboard
Scanned forms ──► OCR ───────────┘                              errors      correction      raw vs fixed
```

1. **Ingest:** a single comment, a CSV/Google Forms export (one column per question), or scanned forms read with Tesseract OCR.
   Every response is tagged `ocr` or `digital`.
2. **Anonymise:** student name/roll-number columns become codes (S0001 ...). Emails, phone numbers, roll-number-like
   codes and roster names inside comments become placeholders.
3. **EDA:** flags words that are not in the dictionary *and* are rare in this dataset (frequent unknown words are treated
   as course vocabulary), plus junk answers, exact/near duplicates and length outliers. EDA flags; it does not correct.
4. **Source-aware correction:** candidates from SymSpell (edit distance ≤ 2), ranked by
   `score = −3.0 × weighted edit distance + 0.5 × log P(word) + 0.3 × context PMI`.
   The edit costs depend on the source:
   * **OCR:** look-alike characters are cheap (l/1/i, o/0, e/c, rn→m, cl→d, vv→w ...)
   * **Digital:** neighbouring keys, dropped vowels, doubled letters, swapped letters are cheap, and short forms
     (gud, pls, bcoz, lec ...) are expanded
   * **Uniform:** all edits cost 1 (baseline for evaluation)
5. **Sentiment:** VADER, TextBlob and (optionally) the transformer `cardiffnlp/twitter-roberta-base-sentiment-latest`,
   each run on the **raw and the corrected** text, so the effect of correction is visible.
6. **Topics and dashboard:** seed keywords per topic (teaching pace, notes, labs ...), with expansion
   *suggested* from co-occurrence in the data and approved by the user. The dashboard ranks topics by their share of
   negative comments, per course.

## Install

Pratikriya runs **entirely on your own computer**. After installation it needs no internet connection
(except a one-time model download if you use the optional transformer), and the app only accepts
connections from your own machine.

**1. Python 3.10 or newer.** On Windows, tick "Add Python to PATH" while installing.

**2. Tesseract OCR** (only needed for scanned forms):
Windows: install from https://github.com/UB-Mannheim/tesseract/wiki and add `C:\Program Files\Tesseract-OCR` to PATH ·
Ubuntu: `sudo apt install tesseract-ocr` · macOS: `brew install tesseract`

**3. Install Pratikriya** (in a virtual environment):

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows   (macOS/Linux: source .venv/bin/activate)

pip install pratikriya-2.0.0-py3-none-any.whl                  # from the release file
pip install "pratikriya-2.0.0-py3-none-any.whl[transformer]"   # ... plus the transformer (large download)
# once published:  pip install pratikriya   or   pip install "pratikriya[transformer]"
# from source:     pip install -e ".[transformer,dev]"
```

## Run

```bash
pratikriya                 # opens the app in your browser at http://localhost:8501
pratikriya --port 8600     # another port
pratikriya evaluate        # run the correction evaluation (see below)
pratikriya --version
```

On Windows you can double-click `run_pratikriya.bat` instead (it activates `.venv` and starts the app).

**Your own banner and photo:** put `banner.png` and/or `ashish.png` in an `assets` folder in the directory you start
Pratikriya from, or in `~/.pratikriya/assets` (Windows: `C:\Users\<you>\.pratikriya\assets`). They replace the built-in images.

**Transformer model:** downloaded from huggingface.co the first time you switch it on (~500 MB), then works offline.
If you see an error about an expired Hugging Face token, run `hf auth logout`.

## Evaluate the correction method

```bash
pratikriya evaluate                                              # built-in synthetic sentences
pratikriya evaluate --input your_clean.csv --text-column comment --repeats 5 --out results.csv
```

The script corrupts clean sentences with OCR-style and typing-style errors, corrects them with the **source-aware**,
**uniform** and **mismatched** (wrong source) models, and reports correction accuracy, false-correction rate and how often
the VADER label matches the clean sentence's label.

Result on the 50 synthetic sentences in `data/samples/clean_feedback.csv` (rate 0.25, 3 repeats, seed 42):

| Source | Method | Correction accuracy | Sentiment agreement, noisy → corrected |
|---|---|---|---|
| digital | source-aware | 0.88 | 0.81 → 0.99 |
| digital | mismatched | 0.76 | 0.81 → 0.97 |
| digital | uniform | 0.81 | 0.81 → 0.97 |
| ocr | source-aware | 0.93 | 0.79 → 0.99 |
| ocr | mismatched | 0.67 | 0.79 → 0.97 |
| ocr | uniform | 0.74 | 0.79 → 0.97 |

**Treat these as a sanity check, not results for a paper.** The noise simulator and the error models were written
with the same assumptions about OCR and typing errors, so the source-aware advantage is likely overstated. For
publishable results, use real noisy text: for example, print clean sentences, handwrite or scan them, and OCR them; or use
a public dataset of real typos.

## Known limitations

* **English only.** Hindi/Marathi words written in Roman script may be "corrected" into English words.
* **Real-word errors are not corrected**: a misspelling that is itself a valid word (*"Lab system are slow"*).
* Lexicon sentiment (VADER/TextBlob) misreads some phrasing, e.g. *"please slow down"* scores positive because of
  "please". The transformer option handles this better.
* Topic matching is keyword-based. Review and edit the keywords on the Dashboard page.

## Data and privacy

Only synthetic examples are included. **Never commit real student feedback to the repository** (`.gitignore` excludes
`data/` except `data/samples/`). Analysis runs locally; the app listens only on your own computer and sends no usage statistics.

## Project structure

```
pyproject.toml                   package definition (pip install .)
src/pratikriya/cli.py            the `pratikriya` command
src/pratikriya/app.py            Streamlit interface (5 pages)
src/pratikriya/evaluate.py       `pratikriya evaluate`
src/pratikriya/modules/          ingest, anonymise, eda, lexicon, correct, sentiment, topics, dashboard, pipeline
src/pratikriya/assets/           default banner and creator image
src/pratikriya/data/samples/     synthetic sample data and scanned forms
tests/test_app.py                python -m pytest tests/
requirements.txt, packages.txt   for Streamlit Community Cloud (main file: src/pratikriya/app.py)
```

## Publishing (for the maintainer)

```bash
pip install build twine
python -m build                  # creates dist/*.whl and dist/*.tar.gz
twine upload dist/*              # needs a PyPI account and API token; test first with --repository testpypi
```

## Licence

MIT. See `LICENSE`.
