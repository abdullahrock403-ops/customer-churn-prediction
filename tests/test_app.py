"""End-to-end tests of the Streamlit demo (runs the real app script headlessly)."""
import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture(scope="module")
def app_path(root):
    return str(root / "app" / "streamlit_app.py")


def run(app_path):
    at = AppTest.from_file(app_path, default_timeout=300).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def metrics(at):
    return {m.label: m.value for m in at.metric}


def caption_text(at):
    return " ".join(c.value for c in at.caption)


def test_default_customer(app_path):
    at = run(app_path)
    assert metrics(at) == {"Risk score": "83%", "Similar churned": "68%",
                           "Send offer?": "Yes ✅"}
    assert "**0.44**" in caption_text(at)
    assert "**0.868**" in caption_text(at)


def test_reproducibility_panel_reports_identical(app_path):
    at = run(app_path)
    repro = [md.value for md in at.markdown if "Model:" in md.value]
    assert repro and "published artifact" in repro[0] and "identical" in repro[0]


def test_load_highest_and_lowest_risk(app_path):
    at = run(app_path)
    at.sidebar.selectbox(key="example").select("Highest-risk test customer")
    at.sidebar.button[0].click().run()
    assert metrics(at)["Risk score"] == "92%"
    assert at.session_state["MonthlyCharges"] == 101.45

    at.sidebar.selectbox(key="example").select("Lowest-risk test customer")
    at.sidebar.button[0].click().run()
    assert metrics(at)["Risk score"] == "4%"
    assert metrics(at)["Send offer?"] == "No"
    assert at.session_state["Contract"] == "Two year"


def test_no_internet_disables_addons(app_path):
    at = run(app_path)
    at.selectbox(key="InternetService").select("No").run()
    assert not at.exception
    assert all(at.selectbox(key=a).disabled for a in ["OnlineSecurity", "TechSupport"])


def test_expensive_offer_raises_threshold(app_path):
    at = run(app_path)
    at.number_input[0].set_value(200.0).run()  # first main-panel input = offer cost
    assert "**0.82**" in caption_text(at)  # matches reports/business_sensitivity.csv


def test_explanations_are_plain_language(app_path):
    at = run(app_path)
    text = " ".join(md.value for md in at.markdown)
    assert "Contract: Month-to-month" in text
    assert "Tenure: 3 months" in text
    assert "is not" not in text  # no confusing double negatives
