"""
LLM Privacy Shield - Consolidated Implementation
A robust system for detecting, masking, and remapping PII when using LLMs

CORE CONCEPT:
1. User sends: "Hi, I'm John Smith at john@email.com"
2. We mask it: "Hi, I'm {{PERSON_1}} at {{EMAIL_1}}"
3. Send masked version to LLM (no privacy leak!)
4. LLM responds with tokens: "Nice to meet you {{PERSON_1}}!"
5. We remap: "Nice to meet you John Smith!"
"""

import spacy
import re
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from collections import defaultdict
import json
import datetime

# Optional: Hugging Face transformers (install with: pip install transformers)
try:
    from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("⚠️  Hugging Face transformers not available. Install with: pip install transformers")


# =============================================================================
# CORE DATA STRUCTURES
# =============================================================================

@dataclass
class PIIEntity:
    """Represents a detected PII entity with metadata"""
    text: str           # Original text (e.g., "john@email.com")
    label: str          # Entity type (e.g., "EMAIL")
    start: int          # Character start position
    end: int            # Character end position
    confidence: float   # Detection confidence (0-1)
    source: str         # Detection method ('spacy', 'huggingface', 'regex')


# =============================================================================
# MAIN PII DETECTOR CLASS
# =============================================================================

class PIIDetector:
    """
    Unified PII detection system using multiple methods:
    - Regex patterns for structured data (email, phone, SSN, etc.)
    - spaCy NER for names, organizations, locations
    - Hugging Face transformers for advanced NER (optional)
    """
    
    def __init__(self, use_huggingface: bool = False, use_gpu: bool = False):
        """
        Initialize the detector with specified models
        
        Args:
            use_huggingface: Whether to use HF transformers (slower but more accurate)
            use_gpu: Whether to use GPU for HF model (requires CUDA)
        """
        print("🔧 Loading PII Detection Models...")
        
        # === REGEX PATTERNS ===
        # These patterns catch structured PII that follows predictable formats.
        # Each label can have several patterns. Some matches are checked again
        # in _validate_regex_match (card checksum, real IP octets, ZIP context).
        self.regex_patterns = {
            'EMAIL': [r'(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'],
            # 555-123-4567, (555) 123-4567, +1 555 123 4567, 555.123.4567, 5551234567
            'PHONE': [r'(?<![\w+])(?:\+?1[-.\s●]?)?(?:\(\d{3}\)\s?|\d{3}[-.\s●]?)\d{3}[-.\s●]?\d{4}\b'],
            # 123-45-6789, 123 45 6789, 123456789 (same separator throughout)
            'SSN': [r'\b(?!000|666|9\d\d)\d{3}([-\s]?)(?!00)\d{2}\1(?!0000)\d{4}\b'],
            # 13 to 19 digits with optional spaces or dashes (Visa, Mastercard, Amex 4-6-5 ...)
            'CREDIT_CARD': [r'\b(?:\d[ -]?){12,18}\d\b'],
            'IP_ADDRESS': [r'(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\d|\.\d)'],
            'DATE_OF_BIRTH': [r'\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})\b'],
            'ZIP_CODE': [r'\b\d{5}(?:-\d{4})?\b'],
            # Credentials: a leaked key is often worse than a leaked name
            # A pattern with a group named v masks only that group (the value,
            # not the "api_key=" in front of it).
            'SECRET': [
                r'\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}',          # OpenAI / Anthropic style
                # Stripe-style live/test keys, including any prefix glued to them
                r'(?<![A-Za-z0-9_-])(?:[A-Za-z0-9-]{1,20}_)?(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9_]{6,}',
                r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b',                    # AWS access key id
                r'\bgh[pousr]_[A-Za-z0-9]{30,}\b',                   # GitHub tokens
                r'\bgithub_pat_[A-Za-z0-9_]{40,}\b',
                r'\bxox[abposr]-[A-Za-z0-9-]{10,}',                  # Slack tokens
                r'\bAIza[0-9A-Za-z_-]{35}\b',                        # Google API key
                r'\bglpat-[A-Za-z0-9_-]{16,}',                       # GitLab
                r'\b(?:hf|npm)_[A-Za-z0-9]{30,}\b',                  # Hugging Face, npm
                r'\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}',     # SendGrid
                # JWT: base64 '{"' header, payload, and a signature that may be
                # short or empty (unsigned "alg: none" tokens are still tokens)
                r'\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{2,}\.[A-Za-z0-9_-]*',
                # The whole key block, or everything after the header if it is cut off
                r'-----BEGIN [A-Z ]*PRIVATE KEY-----(?:[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----|[\s\S]*)',
                # Authorization headers, and Bearer tokens on their own
                r'(?i)\bbearer\s+(?P<v>[A-Za-z0-9._~+/=-]{8,})',
                r'(?i)\bauthorization["\']?\s*[:=]\s*["\']?(?:basic|token)\s+(?P<v>[A-Za-z0-9._~+/=-]{8,})',
                # Credential assignments: api_key=..., API key: ..., "apiKey": "...",
                # my api key is ..., AWS_SECRET_ACCESS_KEY=..., client_secret: ...
                # The value runs to the next space or quote, so symbols in it are
                # masked too. The name prefix is bounded to keep matching fast.
                r'(?i)(?<![A-Za-z0-9_.-])(?:[A-Za-z0-9_.-]{1,40}[_.-])?'
                r'(?:api[ _-]?key|access[ _-]?key(?:[ _-]?id)?|private[_-]key|secret(?:[ _-]?(?:access[ _-]?)?key)?|'
                r'client[ _-]?secret|(?:auth|access|refresh)[ _-]?token|token)'
                r'["\']?(?:\s*(?:=>|[:=])\s*|\s+is\s+)["\']?(?P<v>[^\s"\',;&<>{}()\[\]]{8,})',
            ],
        }
        # Only email matching is case-insensitive; key prefixes like AKIA are not
        self._regex_flags = {'EMAIL': re.IGNORECASE}
        self._regex_confidence = {'CREDIT_CARD': 0.99, 'SECRET': 0.99, 'SSN': 0.96}

        # === SPACY MODEL ===
        # spaCy is great for detecting names, organizations, and locations
        try:
            self.nlp = spacy.load("en_core_web_sm")
            print("✅ spaCy model loaded")
            self.spacy_available = True
        except OSError:
            print("⚠️  spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            self.nlp = None
            self.spacy_available = False
        
        # Map spaCy's labels to our standard labels
        self.spacy_label_map = {
            'PERSON': 'PERSON',
            'ORG': 'ORGANIZATION',
            'GPE': 'LOCATION',        # Geopolitical entity (cities, countries)
            'LOC': 'LOCATION',
            'FAC': 'LOCATION',        # Facilities
            'DATE': 'DATE'
        }
        
        # === HUGGING FACE MODEL (Optional) ===
        # More accurate than spaCy but slower
        self.hf_available = False
        if use_huggingface and HF_AVAILABLE:
            try:
                model_name = "dslim/bert-base-NER"
                self.hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.hf_model = AutoModelForTokenClassification.from_pretrained(model_name)
                
                device = 0 if use_gpu else -1
                self.hf_pipeline = pipeline(
                    "ner",
                    model=self.hf_model,
                    tokenizer=self.hf_tokenizer,
                    aggregation_strategy="simple",
                    device=device
                )
                print("✅ Hugging Face BERT-NER model loaded")
                self.hf_available = True
            except Exception as e:
                print(f"⚠️  Could not load Hugging Face model: {e}")
                self.hf_available = False
        
        # Map HF's labels to our standard labels
        self.hf_label_map = {
            'PER': 'PERSON',
            'ORG': 'ORGANIZATION',
            'LOC': 'LOCATION',
            'MISC': 'MISC'
        }
        
        print("✅ PIIDetector initialized\n")
    
    # =========================================================================
    # DETECTION METHODS
    # =========================================================================
    
    # Unusual spaces and dashes mapped one-to-one to plain ones, so a card or
    # phone number written with them is still found and positions stay valid
    _PLAIN = {**{c: ' ' for c in (0xA0, *range(0x2000, 0x200B), 0x202F, 0x205F, 0x3000)},
              **{c: '-' for c in (*range(0x2010, 0x2016), 0x2212, 0xFF0D)},
              **{c: '"' for c in (0x201C, 0x201D)}, **{c: "'" for c in (0x2018, 0x2019)}}
    
    def _detect_regex(self, text: str) -> List[PIIEntity]:
        """
        Detect PII using regex patterns
        
        This catches things like emails, phone numbers, SSNs that have
        predictable formats
        """
        entities = []
        original, text = text, text.translate(self._PLAIN)
        id_spans = self._identifier_spans(text)
        
        for label, patterns in self.regex_patterns.items():
            flags = self._regex_flags.get(label, 0)
            for pattern in patterns:
                for match in re.finditer(pattern, text, flags):
                    if not self._validate_regex_match(label, match, text):
                        continue
                    group = 'v' if 'v' in match.re.groupindex else 0
                    start, end = match.span(group)
                    if label != 'SECRET' and self._inside_identifier(start, end, id_spans):
                        continue
                    entities.append(PIIEntity(
                        text=original[start:end],
                        label=label,
                        start=start,
                        end=end,
                        confidence=self._regex_confidence.get(label, 0.95),
                        source='regex'
                    ))
        
        return entities
    
    # Machine identifiers that contain digit runs but are not personal data:
    # UUIDs and ISO 8601 timestamps with a time part
    _IDENTIFIER_RES = [
        re.compile(r'\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b'),
        re.compile(r'\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?'),
    ]
    
    def _identifier_spans(self, text: str) -> List[Tuple[int, int]]:
        return [m.span() for r in self._IDENTIFIER_RES for m in r.finditer(text)]
    
    @staticmethod
    def _inside_identifier(start: int, end: int, spans: List[Tuple[int, int]]) -> bool:
        return any(s <= start and end <= e for s, e in spans)
    
    # Words that mark a dotted number as a version, not an IP address
    _VERSION_BEFORE_RE = re.compile(r'(?i)(?:\b(?:version|ver|semver|release)\s*:?\s*v?|(?<![A-Za-z])v)$')
    
    # Two-letter US state and territory codes, used to decide whether a bare
    # five-digit number is really a ZIP code ("Boston, MA 02101")
    US_STATES = set("""AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD
        MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT
        VA WA WV WI WY DC PR GU VI""".split())
    
    @staticmethod
    def _luhn_ok(digits: str) -> bool:
        """Standard Luhn checksum used by all major card networks"""
        total = 0
        for i, ch in enumerate(reversed(digits)):
            d = int(ch)
            if i % 2 == 1:
                d *= 2
                if d > 9:
                    d -= 9
            total += d
        return total % 10 == 0
    
    def _validate_regex_match(self, label: str, match, text: str) -> bool:
        """Second check for patterns that would otherwise over-match"""
        value = match.group()
        
        if label == 'CREDIT_CARD':
            digits = re.sub(r'\D', '', value)
            return 13 <= len(digits) <= 19 and self._luhn_ok(digits)
        
        if label == 'IP_ADDRESS':
            if not all(0 <= int(part) <= 255 for part in value.split('.')):
                return False
            # Ranges reserved for documentation (RFC 5737) never belong to a host
            if value.startswith(('192.0.2.', '198.51.100.', '203.0.113.')):
                return False
            # "version 1.2.3.4", "v4.10.255.254": a version number, not a host
            before = text[max(0, match.start() - 12):match.start()]
            return not self._VERSION_BEFORE_RE.search(before)
        
        if label == 'PHONE':
            # A bare 10-digit run is only a US phone number if the area code
            # could be real (US area codes never start with 0 or 1). This keeps
            # Unix timestamps like 1766889600 visible.
            digits = re.sub(r'\D', '', value)
            if digits[-10:].startswith('000'):
                return False  # 000 is never a real area code
            if digits == value and len(digits) == 10 and digits[0] in '01':
                return False
        
        if label == 'SECRET' and 'v' in match.re.groupindex:
            v = match.group('v')
            # References in code are not credentials: settings.API_TOKEN_V2,
            # getToken2(), $VAR
            after = text[match.end('v'):match.end('v') + 1]
            if after in ('(', '[') or v.startswith('$') or re.fullmatch(
                    r'(?:[A-Za-z_]+\.)+[A-Za-z_]\w*', v) and len(v) < 32:
                return False
            # "token" and "secret" are also ordinary words, so a short value
            # after them needs to look random ("token: refresh_v2" does not)
            if len(v) < 12 and re.search(r'(?i)\b(?:token|secret)["\']?\s*(?:[:=]|is\b)', match.group()) \
                    and re.fullmatch(r'[A-Za-z_]+\d{0,4}', v):
                return False
            # A credential value has at least one digit or mixes cases;
            # "token = something" in prose does not count
            return bool(re.search(r'\d', v) or (re.search(r'[a-z]', v) and re.search(r'[A-Z]', v)))
        
        if label == 'ZIP_CODE':
            # Only treat a five-digit number as a ZIP when something says so:
            # a state code right before it, or the words "zip" / "postal".
            # Otherwise order numbers, ticket ids and counts get masked.
            before = text[max(0, match.start() - 25):match.start()]
            state = re.search(r'\b([A-Z]{2}),?\s+$', before)
            if state and state.group(1) in self.US_STATES:
                return True
            return bool(re.search(r'(?i)\b(?:zip|postal)(?:\s*code)?(?:\s*(?:is|:|#))?\s*$', before))
        
        if label == 'DATE_OF_BIRTH':
            # A date in the future cannot be a date of birth
            years = [p for p in re.split(r'[-/]', value) if len(p) == 4]
            if years and int(years[0]) > datetime.date.today().year:
                return False
        
        return True
    
    def _detect_spacy(self, text: str) -> List[PIIEntity]:
        """
        Detect PII using spaCy NER
        
        spaCy is good at finding names, organizations, and locations
        in natural text
        """
        if not self.spacy_available:
            return []
        
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            if ent.label_ in self.spacy_label_map:
                # Words like "tomorrow" or "last month" are not personal data;
                # only keep spaCy dates that contain a number
                if ent.label_ == 'DATE' and not any(c.isdigit() for c in ent.text):
                    continue
                # spaCy also calls bare numbers like ticket ids "DATE"; a run of
                # digits only counts if it could be a year
                if ent.label_ == 'DATE' and ent.text.isdigit() and len(ent.text) != 4:
                    continue
                # A dotted number is an IP or version; the regex layer decides those
                if re.search(r'\d+\.\d+\.\d+\.\d+', ent.text):
                    continue
                # Log timestamps and UUIDs are machine data, not personal data
                if any(s <= ent.start_char and ent.end_char <= e or
                       ent.start_char <= s < ent.end_char
                       for s, e in self._identifier_spans(text)):
                    continue
                # Real names and places don't contain digits; spaCy sometimes
                # tags hashes or ids like "abcd1234" as people
                if ent.label_ in ('PERSON', 'ORG', 'GPE', 'LOC', 'FAC') and any(c.isdigit() for c in ent.text):
                    continue
                # Short all-caps words like API, IP, RFC or SSN are usually terms,
                # not organizations (known trade-off: IBM or NASA stay visible)
                if ent.label_ == 'ORG' and re.fullmatch(r'[A-Z]{2,5}', ent.text):
                    continue
                entities.append(PIIEntity(
                    text=ent.text,
                    label=self.spacy_label_map[ent.label_],
                    start=ent.start_char,
                    end=ent.end_char,
                    confidence=0.85,  # spaCy doesn't provide confidence scores
                    source='spacy'
                ))
        
        return entities
    
    def _detect_huggingface(self, text: str) -> List[PIIEntity]:
        """
        Detect PII using Hugging Face transformer model
        
        More accurate than spaCy but slower. Good for production use.
        """
        if not self.hf_available:
            return []
        
        try:
            predictions = self.hf_pipeline(text)
            entities = []
            
            for pred in predictions:
                # Extract and map label
                hf_label = pred.get('entity_group', pred.get('entity', ''))
                clean_label = hf_label.replace('B-', '').replace('I-', '')
                standard_label = self.hf_label_map.get(clean_label, clean_label)
                
                entities.append(PIIEntity(
                    text=pred['word'],
                    label=standard_label,
                    start=pred['start'],
                    end=pred['end'],
                    confidence=pred['score'],
                    source='huggingface'
                ))
            
            return entities
        
        except Exception as e:
            print(f"⚠️  HF detection error: {e}")
            return []
    
    def _deduplicate_entities(self, entities: List[PIIEntity]) -> List[PIIEntity]:
        """
        Remove overlapping entities, keeping the highest confidence one
        
        Example: If both spaCy and HF detect "John Smith", keep the one
        with higher confidence.
        
        Strategy:
        1. Sort by confidence (highest first)
        2. Keep entity only if it doesn't overlap with any already kept
        3. Re-sort by position for output
        """
        if not entities:
            return []
        
        # Sort by confidence (highest first)
        entities.sort(key=lambda x: -x.confidence)
        
        deduplicated = []
        
        for entity in entities:
            # Check if this entity overlaps with any already accepted
            overlaps = False
            for accepted in deduplicated:
                if self._entities_overlap(entity, accepted):
                    overlaps = True
                    break
            
            if not overlaps:
                deduplicated.append(entity)
        
        # Sort by start position for final output
        deduplicated.sort(key=lambda x: x.start)
        
        return deduplicated
    
    @staticmethod
    def _entities_overlap(e1: PIIEntity, e2: PIIEntity) -> bool:
        """
        Check if two entities overlap in the text
        
        Example:
        - "John" (0-4) and "Smith" (5-10) → No overlap
        - "John" (0-4) and "John Smith" (0-10) → Overlap!
        """
        return not (e1.end <= e2.start or e2.end <= e1.start)
    
    def detect_pii(self, text: str, 
                   use_spacy: bool = True,
                   use_hf: bool = True,
                   use_regex: bool = True) -> List[PIIEntity]:
        """
        Detect all PII in text using enabled methods
        
        This is the main entry point for PII detection.
        
        Args:
            text: Input text to analyze
            use_spacy: Enable spaCy detection
            use_hf: Enable Hugging Face detection
            use_regex: Enable regex detection
        
        Returns:
            List of deduplicated PIIEntity objects, sorted by position
        """
        all_entities = []
        
        # Collect entities from all enabled sources
        if use_regex:
            all_entities.extend(self._detect_regex(text))
        
        if use_spacy and self.spacy_available:
            all_entities.extend(self._detect_spacy(text))
        
        if use_hf and self.hf_available:
            all_entities.extend(self._detect_huggingface(text))
        
        # Remove duplicates/overlaps (keep highest confidence)
        final_entities = self._deduplicate_entities(all_entities)
        
        return final_entities
    
    # =========================================================================
    # ANONYMIZATION & DEANONYMIZATION
    # =========================================================================
    
    @staticmethod
    def token_label(token: str) -> str:
        """
        Get the PII type from a placeholder: "{{CREDIT_CARD_2}}" -> "CREDIT_CARD"
        
        Splits on the LAST underscore so multi-word labels work.
        """
        return token.strip('{} ').rsplit('_', 1)[0]
    
    def anonymize(self, text: str,
                  existing_map: Optional[Dict[str, str]] = None,
                  **detection_kwargs) -> Tuple[str, Dict[str, str], List[PIIEntity]]:
        """
        Replace PII with tokens like {{PERSON_1}}, {{EMAIL_1}}, etc.
        
        IMPORTANT: We replace from END to START to preserve character positions!
        
        Example:
        Input:  "Hi, I'm John Smith at john@email.com"
        Output: "Hi, I'm {{PERSON_1}} at {{EMAIL_1}}"
        
        Placeholders are stable:
        - the same value always gets the same placeholder, in one message and
          across a conversation (pass the conversation's map as existing_map)
        - numbering follows reading order and continues from existing_map, so a
          new person in turn 2 gets {{PERSON_2}} instead of reusing {{PERSON_1}}
        
        Args:
            text: Input text to anonymize
            existing_map: Placeholders already used in this conversation
            **detection_kwargs: Arguments to pass to detect_pii()
        
        Returns:
            tuple: (anonymized_text, token_to_original_mapping, detected_entities)
            The mapping holds the placeholders used in this text.
        """
        existing_map = existing_map or {}
        
        # Step 1: Detect all PII
        entities = self.detect_pii(text, **detection_kwargs)
        
        if not entities:
            return text, {}, []
        
        # Step 2: Create token mapping, reusing placeholders we already know
        value_to_token = {(self.token_label(t), v): t for t, v in existing_map.items()}
        label_counters = defaultdict(int)  # Highest number used per label
        for token in existing_map:
            label, _, num = token.strip('{}').rpartition('_')
            if num.isdigit():
                label_counters[label] = max(label_counters[label], int(num))
        
        token_map = {}
        entity_tokens = []
        for entity in sorted(entities, key=lambda x: x.start):
            key = (entity.label, entity.text)
            if key not in value_to_token:
                label_counters[entity.label] += 1
                value_to_token[key] = f"{{{{{entity.label}_{label_counters[entity.label]}}}}}"
            token = value_to_token[key]
            token_map[token] = entity.text
            entity_tokens.append((entity, token))
        
        # Step 3: Replace entities from END to START
        # This is critical! If we go start to end, positions shift as we replace
        anonymized = text
        for entity, token in sorted(entity_tokens, key=lambda x: x[0].start, reverse=True):
            anonymized = anonymized[:entity.start] + token + anonymized[entity.end:]
        
        return anonymized, token_map, entities
    
    # Matches {{PERSON_1}} and also {{ PERSON_1 }}, which some models write
    _TOKEN_RE = re.compile(r'\{\{\s*([A-Z][A-Z_]*_\d+)\s*\}\}')
    # Matches PERSON_1 when a model drops the braces
    _BARE_TOKEN_RE = re.compile(r'(?<![\w{])([A-Z][A-Z_]*_\d+)(?![\w}])')
    
    def deanonymize(self, text: str, token_map: Dict[str, str], 
                    skip_tokens: Optional[List[str]] = None) -> str:
        """
        Restore original values from anonymized text
        
        This takes the LLM's response (which contains tokens) and replaces
        them back with the original PII values. It tolerates models that add
        spaces inside the braces or drop the braces altogether.
        
        Example:
        Input:  "Nice to meet you {{PERSON_1}}!"
        Output: "Nice to meet you John Smith!"
        
        Args:
            text: Anonymized text with tokens
            token_map: Mapping from tokens to original values
            skip_tokens: List of specific tokens to NOT replace (keep masked)
        
        Returns:
            Text with original values restored
        """
        skip = set(skip_tokens or [])
        
        def restore(match):
            token = '{{' + match.group(1) + '}}'
            if token in token_map and token not in skip:
                return token_map[token]
            return token if token in token_map else match.group(0)
        
        result = self._TOKEN_RE.sub(restore, text)
        result = self._BARE_TOKEN_RE.sub(restore, result)
        return result
    
    def scan_output(self, text: str,
                    labels: Optional[List[str]] = None) -> Tuple[str, List[PIIEntity]]:
        """
        Check the LLM's reply for PII it was never given, before restoring.
        
        The model only ever sees placeholders, so a real email, phone number,
        card number or key in its reply came from somewhere else: it made it
        up, it recalled it from training data, or a tool or document injected
        it. Any such value is replaced with [REDACTED_<TYPE>].
        
        By default this uses the regex layer only (structured, high-risk types),
        so ordinary names or places the model mentions are not touched.
        
        Returns:
            tuple: (cleaned_text, entities_that_were_redacted)
        """
        token_spans = [(m.start(), m.end()) for m in self._TOKEN_RE.finditer(text)]
        findings = []
        for entity in self._detect_regex(text):
            if labels is not None and entity.label not in labels:
                continue
            if any(not (entity.end <= s or e <= entity.start) for s, e in token_spans):
                continue
            findings.append(entity)
        findings = self._deduplicate_entities(findings)
        
        cleaned = text
        for entity in sorted(findings, key=lambda x: x.start, reverse=True):
            cleaned = cleaned[:entity.start] + f"[REDACTED_{entity.label}]" + cleaned[entity.end:]
        return cleaned, findings
    
    # =========================================================================
    # UTILITY METHODS
    # =========================================================================
    
    def analyze_text(self, text: str) -> Dict[str, Any]:
        """
        Comprehensive analysis of text with detection statistics
        
        Useful for debugging and understanding what was detected.
        
        Returns detailed breakdown of detected PII
        """
        entities = self.detect_pii(text)
        
        # Group by label (PERSON, EMAIL, etc.)
        by_label = defaultdict(list)
        for entity in entities:
            by_label[entity.label].append(entity)
        
        # Group by source (spacy, regex, etc.)
        by_source = defaultdict(list)
        for entity in entities:
            by_source[entity.source].append(entity)
        
        return {
            'text': text,
            'total_entities': len(entities),
            'entities': entities,
            'by_label': dict(by_label),
            'by_source': dict(by_source),
            'label_counts': {label: len(ents) for label, ents in by_label.items()},
            'source_counts': {source: len(ents) for source, ents in by_source.items()}
        }


# =============================================================================
# LLM PIPELINE
# =============================================================================

class PrivacyShieldPipeline:
    """
    Complete pipeline: User Input → Mask PII → LLM → Remap PII → Final Output
    
    This orchestrates the entire flow:
    1. User sends text with PII
    2. We detect and mask PII
    3. Send masked text to LLM
    4. LLM responds (possibly using tokens)
    5. We remap tokens back to original values
    6. Return final output to user
    """
    
    def __init__(self, detector: PIIDetector):
        """
        Initialize pipeline with a PII detector
        
        Args:
            detector: PIIDetector instance
        """
        self.detector = detector
        self.conversation_memory = {}  # Track PII across entire conversation
    
    def process(self, user_input: str, 
                llm_function: callable,
                skip_remap: Optional[List[str]] = None,
                check_output: bool = True,
                verbose: bool = True) -> Dict[str, Any]:
        """
        Complete privacy-preserving LLM pipeline
        
        This is the main function you'll call to process user input through
        the LLM while protecting their privacy.
        
        Args:
            user_input: User's original input (contains PII)
            llm_function: Function that takes masked text and returns LLM response
                         Should have signature: def my_llm(text: str) -> str
            skip_remap: PII label types to keep masked even after LLM responds
                       Example: ['EMAIL', 'CREDIT_CARD'] to keep those masked
            check_output: Redact PII in the reply that the model was never given
            verbose: Print detailed logs of each stage
        
        Returns:
            Dictionary with all pipeline stages and results
        """
        if verbose:
            print("🛡️  LLM Privacy Shield - Processing Request")
            print("=" * 60)
        
        # === STAGE 1: DETECT & MASK PII ===
        if verbose:
            print("\n🔍 Stage 1: Detecting and masking PII...")
        
        # Anonymize the user's input, reusing this conversation's placeholders
        masked_text, token_map, entities = self.detector.anonymize(
            user_input, existing_map=self.conversation_memory)
        
        # Update conversation memory (track PII across multiple turns)
        self.conversation_memory.update(token_map)
        
        if verbose:
            print(f"Original:  {user_input}")
            print(f"Masked:    {masked_text}")
            print(f"Detected:  {len(entities)} PII entities")
            for entity in entities:
                print(f"  • {entity.label} ({entity.source}, {entity.confidence:.2f})")
        
        # === STAGE 2: CALL LLM ===
        if verbose:
            print("\n🤖 Stage 2: Calling LLM with masked text...")
        
        try:
            # Call the LLM with the MASKED text (no PII exposed!)
            llm_response = llm_function(masked_text)
        except Exception as e:
            if verbose:
                print(f"❌ LLM Error: {e}")
            return {
                'error': str(e),
                'original_input': user_input,
                'masked_input': masked_text
            }
        
        if verbose:
            print(f"LLM Response: {llm_response}")
        
        # === STAGE 3: CHECK THE REPLY FOR PII IT WAS NEVER GIVEN ===
        output_findings = []
        checked_response = llm_response
        if check_output:
            checked_response, output_findings = self.detector.scan_output(llm_response)
            if verbose and output_findings:
                print(f"\n🚨 Redacted {len(output_findings)} value(s) the model was never given: "
                      f"{', '.join(e.label for e in output_findings)}")
        
        # === STAGE 4: REMAP ORIGINAL VALUES ===
        if verbose:
            print("\n🔄 Stage 4: Remapping original values...")
        
        # Determine which tokens to skip (keep masked)
        skip_tokens = []
        if skip_remap:
            for token in self.conversation_memory:
                if self.detector.token_label(token) in skip_remap:
                    skip_tokens.append(token)
        
        # Restore original PII values in the LLM's response. The whole
        # conversation map is used, so a reply can mention someone from an
        # earlier turn.
        final_output = self.detector.deanonymize(
            checked_response, self.conversation_memory, skip_tokens)
        
        if verbose:
            print(f"Final Output: {final_output}")
            if skip_tokens:
                print(f"Kept Masked: {skip_tokens}")
            print("\n" + "=" * 60)
        
        # Return all the information about this processing
        return {
            'original_input': user_input,
            'masked_input': masked_text,
            'detected_entities': entities,
            'token_mapping': token_map,
            'llm_response': llm_response,
            'output_findings': output_findings,
            'final_output': final_output,
            'skipped_tokens': skip_tokens,
            'conversation_memory': dict(self.conversation_memory)
        }
    
    def reset(self):
        """Forget this conversation's placeholders (call at end of session)"""
        self.conversation_memory.clear()


# =============================================================================
# DEMO & TESTING
# =============================================================================

def openai_llm(masked_text: str) -> str:
    """
    Mock LLM for testing - simulates how GPT might respond
    
    This is just for demonstration. In production, you'd replace this
    with actual OpenAI API calls, Anthropic API, etc.
    """
    # Extract tokens from the masked text
    tokens = re.findall(r'\{\{[^}]+\}\}', masked_text)
    
    # Generate a response that might include some of the tokens
    if "email" in masked_text.lower():
        name_token = next((t for t in tokens if 'PERSON' in t), '{{PERSON_1}}')
        email_token = next((t for t in tokens if 'EMAIL' in t), '{{EMAIL_1}}')
        return f"I can help you draft an email. {name_token} can be reached at {email_token}."
    
    elif "meeting" in masked_text.lower():
        return f"I'd be happy to help schedule a meeting with {tokens[0] if tokens else 'the person'}."
    
    elif "call" in masked_text.lower() or "phone" in masked_text.lower():
        phone_token = next((t for t in tokens if 'PHONE' in t), None)
        if phone_token:
            return f"You can reach them at {phone_token}."
        return "I can help you with that phone call."
    
    else:
        response = "I understand you're asking about "
        if tokens:
            response += f"{', '.join(tokens[:2])}. "
        response += "I'll help you with that."
        return response


'''def run_demo():
    """Run interactive demo with test cases"""
    print("🚀 LLM Privacy Shield - Demo\n")
    
    # Initialize detector (set use_huggingface=True if you have it installed)
    detector = PIIDetector(use_huggingface=False)
    pipeline = PrivacyShieldPipeline(detector)
    
    # Test cases demonstrating different types of PII
    test_cases = [
        "Hi, I'm John Smith. Email me at john.smith@gmail.com or call 555-123-4567.",
        "I work at Google Inc. in New York. My SSN is 123-45-6789.",
        "Contact Sarah Johnson at sarah@company.org about the project.",
        "My credit card 4532-1234-5678-9012 was charged twice yesterday.",
        "Call Dr. Martinez at (555) 987-6543 or visit 123 Main Street, Boston, MA 02101.",
    ]
    
    print("📋 Running Test Cases:\n")
    
    for i, test_input in enumerate(test_cases, 1):
        print(f"\n{'='*60}")
        print(f"Test Case #{i}")
        print(f"{'='*60}")
        
        result = pipeline.process(
            user_input=test_input,
            llm_function=openai_llm,
            verbose=True
        )
    
    # Interactive mode
    print("\n\n🎮 Interactive Mode (type 'quit' to exit)")
    print("-" * 60)
    print("\nTry entering text with PII like:")
    print("  • 'My email is john@example.com'")
    print("  • 'Call me at 555-1234'")
    print("  • 'I'm Sarah from Microsoft'\n")
   
    while True:
        user_input = input("\n💬 You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not user_input:
            continue
        
        result = pipeline.process(
            user_input=user_input,
            llm_function=openai_llm,
            verbose=True
        )


if __name__ == "__main__":
    run_demo()

'''