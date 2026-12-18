"""Smoke tests: python -m pytest tests/"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from streamlit.testing.v1 import AppTest
from pratikriya.modules.correct import correct_text
from pratikriya.cli import main as cli_main

APP = os.path.join(ROOT, "src", "pratikriya", "app.py")


def test_correction_examples():
    assert correct_text("The teachng is gud", "digital")[0] == "The teaching is good"
    assert correct_text("Lab sessions need more tirne", "ocr")[0] == "Lab sessions need more time"
    assert correct_text("Power BI and OpenCV", "digital")[0] == "Power BI and OpenCV"  # names untouched


def test_single_comment_page():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert any("teaching" in s.value for s in at.success)


def test_all_pages_with_sample():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio[0].set_value("Upload feedback").run()
    at.checkbox[0].check().run()
    run = [b for b in at.button if b.label == "Run analysis"][0]
    run.click().run()
    assert not at.exception
    assert at.session_state.results is not None and len(at.session_state.results) > 200
    for page in ["EDA report", "Dashboard", "About"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page


def test_evaluate_command(tmp_path):
    out = tmp_path / "eval.csv"
    cli_main(["evaluate", "--repeats", "1", "--out", str(out)])
    assert out.exists()
