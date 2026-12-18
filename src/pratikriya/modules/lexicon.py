"""Shared word lists: English dictionary with frequencies, bigrams, education vocabulary and short forms."""
from __future__ import annotations

import math
import os
import re
from functools import lru_cache

import symspellpy

_DICT_DIR = os.path.dirname(symspellpy.__file__)
UNIGRAM_FILE = os.path.join(_DICT_DIR, "frequency_dictionary_en_82_765.txt")
BIGRAM_FILE = os.path.join(_DICT_DIR, "frequency_bigramdictionary_en_243_342.txt")

TOKEN = re.compile(r"[A-Za-z0-9']+")

# Words common in Indian classroom feedback that general dictionaries rank low or miss.
DOMAIN_WORDS = {
    "faculty", "syllabus", "lab", "labs", "practical", "practicals", "assignment", "assignments",
    "viva", "ppt", "ppts", "sir", "mam", "maam", "lecture", "lectures", "tutorial", "tutorials",
    "semester", "curriculum", "course", "courses", "subject", "subjects", "notes", "doubt", "doubts",
    "quiz", "quizzes", "exam", "exams", "marks", "internals", "attendance", "classroom", "projector",
    "teaching", "explanation", "concepts", "coding", "python", "java", "dbms", "dsa", "ai", "ml",
    "online", "offline", "hands", "slides", "handouts", "lms", "moodle", "pbl", "tbl", "ok", "okay",
}

# Short forms typed in digital feedback (used only for source = "digital").
SHORT_FORMS = {
    "u": "you", "ur": "your", "pls": "please", "plz": "please", "plzz": "please", "gud": "good", "gd": "good",
    "bcoz": "because", "bcz": "because", "coz": "because", "cuz": "because", "thx": "thanks", "thnx": "thanks",
    "tnx": "thanks", "nd": "and", "n": "and", "wid": "with", "abt": "about", "tym": "time", "gr8": "great",
    "b4": "before", "lec": "lecture", "lect": "lecture", "lecs": "lectures", "imp": "important", "assgn": "assignment",
    "asgn": "assignment", "pract": "practical", "sem": "semester", "msg": "message", "becoz": "because",
    "v": "very", "vry": "very", "thru": "through", "tho": "though", "wht": "what", "smtimes": "sometimes",
}

# Words left alone even though they are short or not in the dictionary.
SAFE_TOKENS = {"i", "a", "ok", "na", "pbl", "tbl"}


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text or "")


@lru_cache(maxsize=1)
def unigram_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    with open(UNIGRAM_FILE, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 2:
                counts[parts[0]] = int(parts[1])
    top = max(counts.values())
    for w in DOMAIN_WORDS:  # make domain words count as common words
        counts[w] = max(counts.get(w, 0), top // 10_000)
    return counts


@lru_cache(maxsize=1)
def bigram_counts() -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    with open(BIGRAM_FILE, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 3:
                counts[(parts[0], parts[1])] = int(parts[2])
    return counts


def is_known(word: str) -> bool:
    w = word.lower()
    return w in unigram_counts() or w in SAFE_TOKENS or w.isdigit()


@lru_cache(maxsize=1)
def _total_unigrams() -> int:
    return sum(unigram_counts().values())


def log_prob(word: str) -> float:
    """log10 probability of a word in English text (add-one smoothed)."""
    return math.log10((unigram_counts().get(word.lower(), 0) + 1) / _total_unigrams())


def log_freq(word: str) -> float:
    return math.log10(unigram_counts().get(word.lower(), 0) + 1)


def context_pmi(w1: str | None, w2: str | None) -> float:
    """Pointwise mutual information of a word pair (log10).

    Positive when the two words occur together more often than chance, 0 when the pair is unseen
    or a neighbour is missing. Unlike raw bigram counts, PMI does not favour very common words such as
    'is' or 'and', so context breaks ties without overriding the spelling evidence.
    """
    if not w1 or not w2:
        return 0.0
    c = bigram_counts().get((w1.lower(), w2.lower()), 0)
    if c == 0:
        return 0.0
    uni = unigram_counts()
    total = _total_unigrams()
    p12 = c / total
    p1 = (uni.get(w1.lower(), 0) + 1) / total
    p2 = (uni.get(w2.lower(), 0) + 1) / total
    return math.log10(p12 / (p1 * p2))


def log_bigram(w1: str | None, w2: str | None) -> float:
    if not w1 or not w2:
        return 0.0
    return math.log10(bigram_counts().get((w1.lower(), w2.lower()), 0) + 1)
