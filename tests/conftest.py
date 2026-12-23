import contextlib
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

with contextlib.redirect_stdout(io.StringIO()):
    from llm_privacy_shield import PIIDetector, PrivacyShieldPipeline  # noqa: E402


@pytest.fixture(scope="session")
def detector():
    with contextlib.redirect_stdout(io.StringIO()):
        return PIIDetector(use_huggingface=False)


@pytest.fixture
def pipeline(detector):
    return PrivacyShieldPipeline(detector)


@pytest.fixture
def needs_spacy(detector):
    if not detector.spacy_available:
        pytest.skip("spaCy model en_core_web_sm not installed")
