# LLM Privacy Shield

A production-ready solution for protecting sensitive information when using Large Language Models (LLMs). This tool automatically detects and masks personally identifiable information (PII) before sending data to LLM APIs, then restores it in the responses.

## Problem

Users often unknowingly share sensitive information with LLMs:
```
User: "Hi, I'm John Smith. Email me at john.smith@company.com about the contract."
→ Sent directly to LLM servers
→ Logged, potentially used for training, vulnerable to breaches
```

This creates compliance issues for healthcare (HIPAA), finance (PCI-DSS), and enterprise apps (GDPR).

## Solution

Privacy Shield sits between your app and the LLM, masking PII and restoring it in responses:
```
Input:        "Hi, I'm John Smith at john.smith@company.com"
Masked:       "Hi, I'm {{PERSON_1}} at {{EMAIL_1}}"
LLM Response: "Nice to meet you {{PERSON_1}}!"
Output:       "Nice to meet you John Smith!"
```

The LLM never sees actual sensitive data.

## Features

- **Multi-layer detection**: regex, spaCy NER, optional transformer models
- **Context-aware masking**: maintains conversation flow
- **Reversible anonymization**: restores original values, even if the model writes `{{ PERSON_1 }}` or `PERSON_1`
- **Reply check**: redacts emails, phones, cards or keys in the model's reply that it was never given
- **Stable placeholders**: the same value keeps the same placeholder across a whole conversation
- **Selective privacy**: choose which data types remain masked
- **Tested**: 39 pytest tests and a labeled recall benchmark

## Quick Start

1. **Install dependencies**
```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
```

2. **Set your API key**
   
   Create a `.env` file:
```
   OPENAI_API_KEY=sk-your-actual-key-here
```

3. **Run the Streamlit App**
```bash
   streamlit run app.py
```
   - Enter text with PII
   - Choose which types to keep masked (optional)
   - Click "Send to LLM" to see masked input, LLM response, and final output

## Example
```
Input:
Hi, I'm John Smith. My email is john.smith@company.com. Call me at 555-123-4567.

Masked Input (sent to LLM):
Hi, I'm {{PERSON_1}}. My email is {{EMAIL_1}}. Call me at {{PHONE_1}}.

LLM Response:
Hello {{PERSON_1}}, thanks for sharing your contact info {{EMAIL_1}}. I'll call you at {{PHONE_1}}.

Final Output (PII restored):
Hello John Smith, thanks for sharing your contact info john.smith@company.com. I'll call you at 555-123-4567.
```

## What Gets Protected

| Type | Examples |
|------|----------|
| Names | John Smith, Dr. Sarah Johnson |
| Emails | john@example.com, sarah.j@company.org |
| Phone Numbers | 555-123-4567, (555) 123-4567, +1-555-123-4567 |
| SSNs | 123-45-6789 |
| Credit Cards | 4532-1234-5678-9012 |
| Organizations | Google Inc., Microsoft Corporation |
| Locations | New York, San Francisco, CA |
| IP Addresses | 192.168.1.1 |
| ZIP Codes | 02101, 94105-1234 |
| Dates of Birth | 01/15/1990, 1990-01-15 |
| API keys and tokens | OpenAI, Anthropic, Stripe, AWS, GitHub, Slack, Google keys, JWTs, private key headers |

## How It Works

1. **Regex Patterns** – Fast matching for structured data (emails, phones)
2. **spaCy NER** – Context-aware detection (names, orgs, locations)
3. **Transformer Models** (optional) – BERT-based models for high accuracy

Detectors are combined intelligently to maximize coverage and eliminate duplicates.

## Architecture
```
┌──────────┐    ┌──────────┐    ┌─────┐    ┌─────────┐    ┌──────────┐    ┌────────┐
│   User   │───▶│   PII    │───▶│Mask │───▶│   LLM   │───▶│ Restore  │───▶│ Output │
│  Input   │    │ Detector │    │     │    │   API   │    │          │    │        │
└──────────┘    └──────────┘    └─────┘    └─────────┘    └──────────┘    └────────┘
```

## Advanced Features

- **Multi-turn conversations**: placeholders carry across turns without collisions (`pipeline.reset()` clears them)
- **Selective masking**: keep any type masked in the final answer, including `CREDIT_CARD` and other multi-word types
- **Reply check**: `check_output=True` (default) scans the model's reply before restoring values

## Testing and results

```bash
pytest -q                 # 39 tests
python eval/evaluate.py   # recall on the labeled set
```

`eval/pii_eval_set.jsonl` holds 45 made-up sentences with 63 labeled PII values, plus 9 values that must **not** be masked (order numbers, ticket ids, counts). A value counts as protected only if every character of it is masked; masking half a card number counts as a leak.

| Setup | PII values protected | Sentences with any leak | Non-PII wrongly masked | Median time |
|---|---|---|---|---|
| Before fixes, regex only | 26/63 (41%) | 27/45 | 5/9 | under 0.1 ms |
| Before fixes, regex + spaCy | 53/63 (84%) | 10/45 | 6/9 | about 4 ms |
| After fixes, regex only | 38/63 (60%) | 18/45 | 0/9 | under 0.1 ms |
| After fixes, regex + spaCy | 61/63 (97%) | 2/45 | 0/9 | about 4 ms |

Measured Dec 23, 2026 with spaCy `en_core_web_sm`. The two remaining leaks are an organization ("Stripe") and a person's name in a busy sentence, both missed by spaCy's small model. The labeled set was written by the author alongside the fixes, so treat these as a regression check, not an independent benchmark. The optional BERT layer was not measured.

## Use Cases

Protects patient data in healthcare chatbots, screens customer info in support tools, anonymizes candidate details in HR systems, and safeguards financial information in banking applications.

## Security

- API keys loaded from `.env` (gitignored by default)
- Token mappings live in memory only; call `pipeline.reset()` at the end of a session
- Verbose logs list detected types, not values

## Limitations

- Context leakage possible through conversational patterns (a rare job title plus a city can still identify someone)
- Names and organizations depend on spaCy's small English model, which misses some
- spaCy sometimes masks acronyms like SSN or TCP as organizations (harmless but noisy)
- Bare 9-digit numbers are masked as SSNs, to err on the safe side
- The reply check covers structured types only (email, phone, card, SSN, IP, keys), not names
- English language only
- Tool-call arguments, retrieved documents and app logs are not covered yet

## Contributing

Contributions welcome! Areas of interest:
- Add new PII patterns
- Support more languages
- Integrate additional LLM providers
- Optimize performance
- Add more labeled test sentences


## Acknowledgments

Built with spaCy, Hugging Face Transformers, and OpenAI Python SDK.
