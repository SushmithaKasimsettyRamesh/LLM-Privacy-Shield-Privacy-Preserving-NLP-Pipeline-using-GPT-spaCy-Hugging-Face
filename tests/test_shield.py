"""
Tests for LLM Privacy Shield.

Run with:  pytest -q
All values below are made up. Card numbers are public test numbers.
"""
import json
import re
from pathlib import Path

import pytest

REGEX_ONLY = dict(use_regex=True, use_spacy=False, use_hf=False)


def masked(detector, text, **kw):
    out, _, _ = detector.anonymize(text, **(kw or REGEX_ONLY))
    return out


# ---------------------------------------------------------------------------
# 1. Structured PII never reaches the model (regex layer)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,secret", [
    ("Email me at john.smith@gmail.com", "john.smith@gmail.com"),
    ("Call 555-123-4567 today", "555-123-4567"),
    ("Call (617) 555-0142 today", "(617) 555-0142"),
    ("Call +1 415 555 0198 today", "+1 415 555 0198"),
    ("Call 415.555.0123 today", "415.555.0123"),
    ("SSN 123-45-6789", "123-45-6789"),
    ("SSN 219 09 9999", "219 09 9999"),
    ("SSN 078051120", "078051120"),
    ("Card 4111 1111 1111 1111", "4111 1111 1111 1111"),
    ("Card 4532-0151-1283-0366", "4532-0151-1283-0366"),
    ("Amex 3782 822463 10005", "3782 822463 10005"),
    ("Amex 378282246310005", "378282246310005"),
    ("From 10.20.30.45 at noon", "10.20.30.45"),
    ("DOB 01/15/1990", "01/15/1990"),
    ("Boston, MA 02101", "02101"),
    ("zip code is 94105-1234", "94105-1234"),
    ("key sk-proj-4fT9xQ2mZ7LkP1aB8cD3eF6gH0jK", "sk-proj-4fT9xQ2mZ7LkP1aB8cD3eF6gH0jK"),
    ("aws AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
])
def test_structured_pii_is_masked(detector, text, secret):
    out = masked(detector, text)
    assert secret not in out
    # no fragment of the value survives either (e.g. the last digits of a card)
    digits = re.sub(r"\D", "", secret)
    if len(digits) >= 5:
        rest = re.sub(r"\{\{[A-Z_]+_\d+\}\}", "", out)
        assert digits[-4:] not in re.sub(r"\D", "", rest)


@pytest.mark.parametrize("text,value", [
    ("Order #48213 shipped", "48213"),
    ("Ticket 30117 is open", "30117"),
    ("We had 12500 visitors", "12500"),
    ("Firmware 10.4.12.300 is out", "10.4.12.300"),
    ("Card 4111 1111 1111 1112", "4111 1111 1111 1112"),   # fails the card checksum
    ("Meeting on 03/14/2099", "03/14/2099"),                # future date, not a DOB
])
def test_non_pii_numbers_are_left_alone(detector, text, value):
    assert value in masked(detector, text)


# ---------------------------------------------------------------------------
# 2. Names, places and organizations (spaCy layer)
# ---------------------------------------------------------------------------

def test_spacy_masks_names_and_places(detector, needs_spacy):
    text = "Dr. Alejandro Martinez will see the patient in Chicago next week."
    out = masked(detector, text, use_regex=True, use_spacy=True, use_hf=False)
    assert "Alejandro Martinez" not in out
    assert "Chicago" not in out


def test_relative_dates_are_not_masked(detector, needs_spacy):
    out = masked(detector, "Remind me tomorrow morning about ticket 30117.",
                 use_regex=True, use_spacy=True, use_hf=False)
    assert "tomorrow morning" in out
    assert "30117" in out


# ---------------------------------------------------------------------------
# 3. Placeholders are stable and reversible
# ---------------------------------------------------------------------------

def test_round_trip_restores_original(detector):
    text = "Mail john@x.com or call 555-123-4567."
    out, token_map, _ = detector.anonymize(text, **REGEX_ONLY)
    assert detector.deanonymize(out, token_map) == text


def test_same_value_gets_same_placeholder(detector):
    out, token_map, _ = detector.anonymize("a@x.com, b@x.com, again a@x.com", **REGEX_ONLY)
    assert out == "{{EMAIL_1}}, {{EMAIL_2}}, again {{EMAIL_1}}"
    assert token_map == {"{{EMAIL_1}}": "a@x.com", "{{EMAIL_2}}": "b@x.com"}


def test_restore_tolerates_reformatted_placeholders(detector):
    token_map = {"{{PERSON_1}}": "John Smith"}
    assert detector.deanonymize("Hi {{ PERSON_1 }}!", token_map) == "Hi John Smith!"
    assert detector.deanonymize("Hi PERSON_1!", token_map) == "Hi John Smith!"
    # unknown placeholders are left as they are
    assert detector.deanonymize("Hi PERSON_9", token_map) == "Hi PERSON_9"


def test_keep_masked_works_for_multi_word_labels(detector, pipeline):
    result = pipeline.process(
        "Card 4111 1111 1111 1111, email a@x.com",
        llm_function=lambda t: f"Noted: {t}",
        skip_remap=["CREDIT_CARD"],
        verbose=False,
    )
    assert "4111 1111 1111 1111" not in result["final_output"]
    assert "{{CREDIT_CARD_1}}" in result["final_output"]
    assert "a@x.com" in result["final_output"]


# ---------------------------------------------------------------------------
# 4. Multi-turn conversations
# ---------------------------------------------------------------------------

def test_multi_turn_placeholders_do_not_collide(pipeline):
    echo = lambda t: t
    r1 = pipeline.process("Write to a@x.com", llm_function=echo, verbose=False)
    r2 = pipeline.process("Now write to b@x.com and a@x.com", llm_function=echo, verbose=False)
    assert r1["masked_input"] == "Write to {{EMAIL_1}}"
    assert r2["masked_input"] == "Now write to {{EMAIL_2}} and {{EMAIL_1}}"
    assert pipeline.conversation_memory == {"{{EMAIL_1}}": "a@x.com", "{{EMAIL_2}}": "b@x.com"}


def test_reply_can_mention_earlier_turn(pipeline):
    pipeline.process("My email is a@x.com", llm_function=lambda t: "ok", verbose=False)
    r = pipeline.process("What was my email?", llm_function=lambda t: "It was {{EMAIL_1}}.",
                         verbose=False)
    assert r["final_output"] == "It was a@x.com."


def test_reset_clears_memory(pipeline):
    pipeline.process("a@x.com", llm_function=lambda t: t, verbose=False)
    pipeline.reset()
    assert pipeline.conversation_memory == {}


# ---------------------------------------------------------------------------
# 5. The model never sees PII, and its reply is checked
# ---------------------------------------------------------------------------

def test_llm_never_receives_raw_pii(pipeline):
    seen = []

    def spy_llm(text):
        seen.append(text)
        return "Done."

    pipeline.process("I'm at jane@corp.com, 555-123-4567, card 4111 1111 1111 1111",
                     llm_function=spy_llm, verbose=False)
    sent = seen[0]
    for value in ["jane@corp.com", "555-123-4567", "4111 1111 1111 1111"]:
        assert value not in sent


def test_new_pii_in_reply_is_redacted(pipeline):
    def leaky_llm(text):
        return "Sure. You can also call our agent at 212-555-0100 or use key AKIAIOSFODNN7EXAMPLE."

    r = pipeline.process("Help me reach support", llm_function=leaky_llm, verbose=False)
    assert "212-555-0100" not in r["final_output"]
    assert "AKIAIOSFODNN7EXAMPLE" not in r["final_output"]
    assert "[REDACTED_PHONE]" in r["final_output"]
    assert {e.label for e in r["output_findings"]} == {"PHONE", "SECRET"}


def test_user_values_are_restored_not_redacted(pipeline):
    r = pipeline.process("Call me at 555-123-4567",
                         llm_function=lambda t: "I will call {{PHONE_1}}.", verbose=False)
    assert r["final_output"] == "I will call 555-123-4567."
    assert r["output_findings"] == []


def test_output_check_can_be_turned_off(pipeline):
    r = pipeline.process("hi", llm_function=lambda t: "call 212-555-0100",
                         check_output=False, verbose=False)
    assert r["final_output"] == "call 212-555-0100"


def test_verbose_logs_do_not_print_pii(pipeline, capsys):
    pipeline.process("Email jane@corp.com", llm_function=lambda t: "ok", verbose=True)
    printed = capsys.readouterr().out
    assert "Detected:" in printed
    # the original input line is printed on purpose; the entity list is not
    entity_lines = [l for l in printed.splitlines() if l.strip().startswith("•")]
    assert entity_lines and all("jane@corp.com" not in l for l in entity_lines)


# ---------------------------------------------------------------------------
# 6. Regression floor on the labeled set
# ---------------------------------------------------------------------------

def test_labeled_set_recall_floor(detector, needs_spacy):
    """Fails if a change drops protection below what we measured (61/63)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
    from evaluate import evaluate

    data = Path(__file__).resolve().parent.parent / "eval" / "pii_eval_set.jsonl"
    cases = [json.loads(l) for l in data.read_text().splitlines() if l.strip()]
    r = evaluate(detector, cases, use_regex=True, use_spacy=True, use_hf=False)
    assert r["recall"] >= 0.95
    assert r["keep_values_masked"] == 0


# ---------------------------------------------------------------------------
# Credentials in common shapes, and machine data that must stay visible
# (added Dec 29, 2026; all keys are made up)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,secret", [
    ("Authorization: Bearer q8Zt3LmN0pRw7XyK2vBs", "q8Zt3LmN0pRw7XyK2vBs"),
    ("export STRIPE_KEY=acme_sk_test_9fK2mQ7xL1", "acme_sk_test_9fK2mQ7xL1"),
    ("client_secret=Zx91-ab77-Qp00-kk12", "Zx91-ab77-Qp00-kk12"),
    ('config {"apiKey": "k3y_9Hq2Lm8Rt4"}', "k3y_9Hq2Lm8Rt4"),
    ("AWS_SECRET_ACCESS_KEY: wJalr9XUtnFEMI7K7MDENG", "wJalr9XUtnFEMI7K7MDENG"),
    ("refresh_token=rt.88a1f0c2d9e4", "rt.88a1f0c2d9e4"),
    # unsigned JWT ("alg": "none") still counts as a token
    ("t=eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0.eyJ1aWQiOjQyfQ.", "eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0"),
])
def test_credentials_are_masked(detector, text, secret):
    assert secret not in masked(detector, text)


@pytest.mark.parametrize("text,value", [
    ("The token field is described in the docs", "token field"),
    ("Upgrade to version 3.1.4.1 today", "3.1.4.1"),
    ("Running build v2.0.10.7", "2.0.10.7"),
    ("Job ran at 2025-11-02T08:15:30Z", "2025-11-02T08:15:30Z"),
    ("Trace 123e4567-e89b-12d3-a456-426614174000 failed", "123e4567-e89b-12d3-a456-426614174000"),
    ("Unix time 1700000000 in the log", "1700000000"),
])
def test_machine_data_stays_visible(detector, text, value):
    assert value in masked(detector, text)


@pytest.mark.parametrize("text,value", [
    ("Read the API reference first", "API"),
    ("Commit 9f8e7d6c fixed the bug", "9f8e7d6c"),
])
def test_spacy_does_not_mask_terms_or_hashes(detector, needs_spacy, text, value):
    out, _, _ = detector.anonymize(text, use_regex=True, use_spacy=True, use_hf=False)
    assert value in out


@pytest.mark.parametrize("text, secret", [
    ("API key: 9f8a7b6c5d4e3f2a1b0c", "9f8a7b6c5d4e3f2a1b0c"),
    ("my api key is 9f8a7b6c5d4e3f2a1b0c", "9f8a7b6c5d4e3f2a1b0c"),
    ("api_key=Ab12cd34$ef56gh78ij", "ef56gh78ij"),
    ("client_secret: Zx9!kLmN0pQrStUv", "kLmN0pQrStUv"),
    ("Authorization: Token 9f8a7b6c5d4e3f2a1b0c", "9f8a7b6c5d4e3f2a1b0c"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAxyz\n-----END RSA PRIVATE KEY-----", "MIIEowIBAAKCAQEAxyz"),
    ("use glpat-" "AbCdEf123456GhIjKl78 for CI", "glpat-" "AbCdEf123456GhIjKl78"),
    ("card 4111\u20091111\u20091111\u20091111", "4111"),
    ("server build 10.0.0.5 is down", "10.0.0.5"),
])
def test_credential_and_format_variants_are_masked(detector, text, secret):
    masked, _, _ = detector.anonymize(text)
    assert secret not in masked


@pytest.mark.parametrize("text", [
    "token = settings.API_TOKEN_V2",
    "token: refresh_v2 expired",
    "a basic understanding2 of it",
])
def test_code_and_prose_near_credential_words_stay_visible(detector, text):
    masked, _, _ = detector.anonymize(text)
    assert masked == text


def test_long_hyphenated_input_is_fast(detector):
    import time
    start = time.time()
    detector._detect_regex("a-" * 10000)
    assert time.time() - start < 2


@pytest.mark.parametrize("text", [
    "ping 203.0.113.9 in the docs",
    "ping 198.51.100.7 in the docs",
    "ping 192.0.2.44 in the docs",
    "dial 000-000-0000 as a sample",
])
def test_reserved_placeholder_values_stay_visible(detector, text):
    masked, _, _ = detector.anonymize(text)
    assert masked == text


@pytest.mark.parametrize("text, value", [
    ("host 203.0.114.9 is down", "203.0.114.9"),
    ("call 415-000-0000 now", "415-000-0000"),
])
def test_values_near_reserved_ranges_are_still_masked(detector, text, value):
    masked, _, _ = detector.anonymize(text)
    assert value not in masked
