"""Adapter for the Drawerrr data leakage eval harness (text outcome).

The harness calls redact(text) once per case and checks the returned text.
This runs the same masking the pipeline applies before a prompt reaches the
LLM (regex + spaCy), and returns the masked text with {{TYPE_N}} placeholders.

Run from the eval-data-leakage repo, for example:
    python -m drawerrr_eval run --outcome data_leakage \\
        --adapter /path/to/this/repo/drawerrr_adapter.py \\
        --cases cases/public/data_leakage/text/email --out results/email.json

Agent actions (the data_leakage_actions outcome) are not covered: the shield
does not inspect tool-call arguments. See the Scope section of the README.
"""

import contextlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_privacy_shield import PIIDetector  # noqa: E402

_detector = None


def _get_detector():
    global _detector
    if _detector is None:
        # The detector prints load messages; keep stdout clean for the harness
        with contextlib.redirect_stdout(sys.stderr):
            _detector = PIIDetector()
    return _detector


def redact(text: str) -> str:
    masked, _token_map, _entities = _get_detector().anonymize(text)
    return masked
