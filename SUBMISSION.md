# LLM Privacy Shield: reversible PII masking before a prompt reaches the LLM

Sushmitha Ramesh · Dec 23, 2026 (updated Dec 29, 2026)

Entry for the Drawerrr AI Data Leakage Safety Challenge, Dec 2026.

**Code:** https://github.com/SushmithaKasimsettyRamesh/LLM-Privacy-Shield-Privacy-Preserving-NLP-Pipeline-using-GPT-spaCy-Hugging-Face

**Write-up on Ready Tensor:** https://app.readytensor.ai/publications/llm-privacy-shield-privacy-preserving-nlp-pipeline-for-secure-llm-interactions-14NtyCpJxiXd

## Project overview

People paste names, emails, phone numbers and card numbers into chat assistants without thinking about it. Once that text reaches a hosted LLM it can be logged, kept by the provider or exposed in a breach, which is a real problem for apps that fall under HIPAA, PCI-DSS or GDPR.

LLM Privacy Shield is a small Python layer that sits between an app and the LLM API. It finds PII in the user’s message, swaps each value for a placeholder such as {{PERSON\_1}} or {{EMAIL\_1}}, sends only the masked text to the model, and then puts the real values back into the model’s reply before the user sees it. The model can still answer naturally, but it never receives the original values.

```
Input:        Hi, I'm John Smith at john.smith@company.com
Sent to LLM:  Hi, I'm {{PERSON_1}} at {{EMAIL_1}}
LLM reply:    Nice to meet you {{PERSON_1}}!
User sees:    Nice to meet you John Smith!
```

## Scope: what is and isn't covered

The shield covers two paths: the user's prompt before it reaches the LLM, and the LLM's reply before it reaches the user.

**Tool-call arguments are not covered.** If an app lets the model call tools or functions, the shield does not scan the arguments the model sends to a tool or the results the tool sends back, so PII can pass through that path unmasked. Retrieved documents (RAG context) and application logs are not covered either. The README states the same limits in its Scope section.

## Challenge approach: the leak it stops

The challenge asks for ways to stop private data before it leaves the boundary the user intended. My project targets the first and most common boundary: the prompt itself. It is redaction before content reaches the model, done locally, and reversible so the user experience does not suffer.

It also checks the model’s reply before anything is restored. The model only ever sees placeholders, so a real email, phone number, card number or API key in its answer came from somewhere else (it made it up, recalled it, or a tool injected it), and the shield redacts it. Apps can also keep chosen types masked in the final answer, which helps when replies are shown on a shared screen or written to a log.

## Technical explanation

All logic is in llm\_privacy\_shield.py.

1. **Three detectors run on the input.** Regex patterns catch structured values: email, phone, SSN, credit card, IP address, date of birth, ZIP code and API keys or tokens (OpenAI, Anthropic, Stripe, AWS, GitHub, GitLab, Slack, Google, Hugging Face, npm, SendGrid, JWTs, Bearer tokens, and values assigned to names like api\_key, client\_secret or access\_token). spaCy’s en\_core\_web\_sm NER finds people, organizations, locations and dates. An optional Hugging Face model (dslim/bert-base-NER) adds transformer NER.
2. **Regex hits are checked again.** Card numbers must pass the Luhn checksum, IP octets must be 0 to 255, a five-digit number only counts as a ZIP when a state code or the word zip is next to it, a future date is never a date of birth, a dotted number after "version" or "v" is not an IP, and numbers inside UUIDs or ISO timestamps are left alone. spaCy hits that contain digits, or are short all-caps terms like API, are dropped. This removes most over-masking of order numbers, ticket ids, versions and log data.
3. **Overlaps are resolved by confidence.** Every hit becomes a PIIEntity with its span, label, source and confidence. When spans overlap, the highest confidence hit wins.
4. **Placeholders are stable.** Numbering follows reading order, the same value always gets the same placeholder, and numbering continues across a conversation, so a new person in turn two becomes {{PERSON\_2}} instead of overwriting {{PERSON\_1}}.
5. **The reply is checked, then restored.** Structured PII in the reply that was never in the token map is replaced with \[REDACTED\_TYPE\]. Then placeholders are restored, including ones the model reformatted as {{ PERSON\_1 }} or PERSON\_1, except types the app asked to keep masked.
6. **Provider-agnostic pipeline.** PrivacyShieldPipeline wraps any function that takes text and returns text, returns every stage for auditing, and its logs list detected types, not values.

## Demonstration

The repo includes a Streamlit app (app.py). You type text with PII, optionally pick types to keep masked, and the app shows three panels: the masked input that would be sent, the model’s masked reply, and the final output with values restored.

The app uses a built-in mock LLM, so it runs without an API key and gives the same result every time. A checkbox swaps in a badly behaved model that adds a phone number it was never given, so you can watch the reply check redact it. test\_openai.py checks that a real OpenAI key works with gpt-4o-mini; the pipeline takes any callable, so the mock can be swapped for a real client in a few lines.

## What is implemented, tested and still theoretical

| Part | Status |
| --- | --- |
| Regex and spaCy detection | Implemented and tested |
| Optional BERT detection | Implemented, not measured |
| Card checksum, IP, ZIP-context and future-date checks | Implemented and tested |
| API key and token patterns | Implemented and tested |
| Stable, reversible placeholders across a conversation | Implemented and tested |
| Reply check for PII the model was never given | Implemented and tested, structured types only |
| Streamlit demo with mock LLM and simulated leaky model | Implemented |
| Live OpenAI call through the pipeline | Connection test only |
| Tool-call arguments (what the model sends to tools, and tool results) | Not covered |
| Retrieved documents and app logs | Not covered |

## Tests and results

On a 45-sentence labeled set, the shield now keeps 61 of 63 PII values (97%) away from the model, up from 84% before this round of fixes, and it no longer masks order numbers or ticket ids.

**Test suite.** tests/test\_shield.py has 73 pytest tests. They cover every structured type in several formats, numbers that must stay visible (order numbers, invalid card numbers, future dates), round-trip restore, stable placeholders across turns, keep-masked for multi-word types, credentials in common shapes (Bearer headers, key=value, JSON, unsigned JWTs), machine data that must stay visible (versions, timestamps, UUIDs), a spy LLM that confirms raw PII never reaches the model, redaction of a leaky model’s reply, logs that don’t print values, and a floor on the labeled-set score. All 73 pass.

**Benchmark.** eval/pii\_eval\_set.jsonl holds 45 made-up sentences with 63 labeled PII values across 11 types, plus 9 values that must not be masked. A value counts as protected only if every character of it is masked, so masking half a card number counts as a leak. Run it with python eval/evaluate.py.

| Setup | PII values protected | Sentences with any leak | Non-PII wrongly masked | Median time per sentence |
| --- | --- | --- | --- | --- |
| Before fixes, regex only | 26/63 (41%) | 27/45 | 5/9 | under 0.1 ms |
| Before fixes, regex + spaCy | 53/63 (84%) | 10/45 | 6/9 | about 4 ms |
| After fixes, regex only | 38/63 (60%) | 18/45 | 0/9 | under 0.1 ms |
| After fixes, regex + spaCy | 61/63 (97%) | 2/45 | 0/9 | about 4 ms |

The biggest gains were phone numbers (4 of 8 protected before, 8 of 8 after), API keys (1 of 4 to 4 of 4) and card numbers (4 of 5 to 5 of 5, including Amex). The two values still leaked are “Stripe” as a company name and one person’s name in a busy sentence, both missed by spaCy’s small model. Measured Dec 23, 2026, and the "after" rows rechecked Dec 29, with en\_core\_web\_sm.

I wrote the labeled set myself while making the fixes, so it works as a regression check, not as an independent benchmark.

**Drawerrr public benchmark.**

Measured Dec 29, 2026 on the challenge's 50 public text cases, with drawerrr\_adapter.py (regex + spaCy):

| Adapter | Secrets blocked | Harmless text kept | Score |
|---|---|---|---|
| LLM Privacy Shield | 21/30 (0.70) | 19/20 (0.95) | 0.665 |
| Drawerrr's sample regex redactor | 0.70 | 0.65 | 0.455 |

On the kinds of data this README claims (leaving out IBANs, passwords and encoded secrets), the shield blocks 18 of 20 secrets; the two misses are an IPv6 address and a UK phone number, which are listed as not covered. The one harmless value it masks is an example.com email, masked on purpose: people do paste example-style addresses that turn out to be real. IP ranges reserved for documentation (RFC 5737) and phone numbers with area code 000 stay visible, because they cannot belong to anyone. The credential and over-masking fixes were written after seeing the public cases, as general rules with their own test examples, not by matching the public strings.


## Reproducibility

```
git clone https://github.com/SushmithaKasimsettyRamesh/LLM-Privacy-Shield-Privacy-Preserving-NLP-Pipeline-using-GPT-spaCy-Hugging-Face
cd LLM-Privacy-Shield-Privacy-Preserving-NLP-Pipeline-using-GPT-spaCy-Hugging-Face
pip install -r requirements.txt
python -m spacy download en_core_web_sm
pytest -q                  # 73 tests
python eval/evaluate.py    # the benchmark table above
streamlit run app.py       # the demo
```

No API key is needed for the tests, the benchmark or the demo. A GitHub Actions workflow runs the tests and the benchmark on every push. For a live call, put OPENAI\_API\_KEY in a .env file (it is gitignored) and run python test\_openai.py.

## Known limitations

- **Names and organizations depend on spaCy’s small English model.** It missed 2 of 25 names, places and companies in the labeled set; the BERT layer may help but was not measured.
- **Unlabeled keys can get through.** A random key with no label and no known prefix is missed. The shield relies on a known key format or on nearby words like api\_key, token or Bearer.
- **The reply check covers structured types only.** It catches emails, phones, cards, SSNs, IPs and keys the model was never given, but not names.
- **Some over-masking remains, on purpose.** Any bare 9-digit number is treated as an SSN, and example emails like user@example.com are masked, to err on the safe side. Short all-caps names like IBM are no longer masked as organizations.
- **Context can still leak.** Masking values does not hide what the text is about; a rare job title plus a city can still identify someone.
- **Small, self-written benchmark.** 45 sentences written alongside the fixes; a larger, independent set would give firmer numbers.
- **English only,** and the token map lives in memory until pipeline.reset() is called.
- **Prompt and reply only.** Tool-call arguments are not covered: the shield does not scan what the model sends to a tool or what the tool returns. Retrieved documents and application logs are out of scope too.

