from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(REPO_ROOT / "app.py")
MODEL_PATH = REPO_ROOT / "artifacts" / "smartmail_model.joblib"


def test_app_boots_and_navigates():
    if not MODEL_PATH.exists():
        pytest.skip("Model artifact not trained yet.")
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    # Trigger example click and verify result renders cleanly.
    at.button(key="ex_phish_bank").click().run()
    assert not at.exception
    assert any("Spam" in m.value or "Phishing" in m.value for m in at.subheader)

    # Switch to Batch scanner page.
    at.switch_page("app_pages/batch.py").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception

    # Switch to Model lab page.
    at.switch_page("app_pages/model_lab.py").run()
    assert not at.exception
