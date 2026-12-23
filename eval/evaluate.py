"""
Measure how much PII LLM Privacy Shield keeps away from the LLM.

For every labeled sentence in pii_eval_set.jsonl we run the detector and check:

  * protected  - every character of a labeled PII value is inside a masked span,
                 so none of it would reach the LLM (partial masking counts as a leak)
  * type match - the span that covers it carries the expected label
  * over-masked - a "keep" value (order numbers, ticket ids, ...) got masked
  * false positives - masked spans that touch no labeled PII value

Usage:
    python eval/evaluate.py                       # evaluates ./llm_privacy_shield.py
    python eval/evaluate.py --module path/to/llm_privacy_shield.py
    python eval/evaluate.py --hf                  # also run the optional BERT layer
    python eval/evaluate.py --json results.json   # save the numbers
"""
import argparse
import contextlib
import importlib.util
import io
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODULE = HERE.parent / "llm_privacy_shield.py"
DEFAULT_DATA = HERE / "pii_eval_set.jsonl"


def load_module(path):
    spec = importlib.util.spec_from_file_location("shield_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


def find_span(text, value):
    start = text.find(value)
    if start < 0:
        raise ValueError(f"value {value!r} not found in {text!r}")
    return start, start + len(value)


def covered(span, entities):
    """True if every non-space character of span lies inside some entity."""
    start, end = span
    for i in range(start, end):
        if not any(e.start <= i < e.end for e in entities):
            return False
    return True


def overlaps(span, e):
    return not (e.end <= span[0] or span[1] <= e.start)


def evaluate(detector, cases, **detect_kwargs):
    per_type = defaultdict(lambda: {"total": 0, "protected": 0, "type_ok": 0})
    keep_total = keep_masked = 0
    false_pos = 0
    leaked_sentences = 0
    leaks = []
    overmasked = []
    times = []

    for case in cases:
        text = case["text"]
        t0 = time.perf_counter()
        ents = detector.detect_pii(text, **detect_kwargs)
        times.append((time.perf_counter() - t0) * 1000)

        gold_spans = []
        sentence_leaked = False
        for label, value in case["pii"]:
            span = find_span(text, value)
            gold_spans.append(span)
            stats = per_type[label]
            stats["total"] += 1
            if covered(span, ents):
                stats["protected"] += 1
                if any(overlaps(span, e) and e.label == label for e in ents):
                    stats["type_ok"] += 1
            else:
                sentence_leaked = True
                leaks.append((case["id"], label, value))
        if sentence_leaked:
            leaked_sentences += 1

        for value in case.get("keep", []):
            keep_total += 1
            span = find_span(text, value)
            if any(overlaps(span, e) for e in ents):
                keep_masked += 1
                overmasked.append((case["id"], value))

        for e in ents:
            if not any(overlaps(s, e) for s in gold_spans):
                false_pos += 1

    total = sum(s["total"] for s in per_type.values())
    protected = sum(s["protected"] for s in per_type.values())
    return {
        "items": total,
        "protected": protected,
        "recall": protected / total if total else 0.0,
        "sentences": len(cases),
        "sentences_with_a_leak": leaked_sentences,
        "keep_values": keep_total,
        "keep_values_masked": keep_masked,
        "false_positive_spans": false_pos,
        "median_ms": statistics.median(times),
        "per_type": {k: dict(v) for k, v in sorted(per_type.items())},
        "leaks": leaks,
        "overmasked": overmasked,
    }


def print_report(name, r):
    print(f"\n=== {name} ===")
    print(f"PII values protected: {r['protected']}/{r['items']} ({r['recall']:.0%})")
    print(f"Sentences with any leak: {r['sentences_with_a_leak']}/{r['sentences']}")
    print(f"Non-PII values wrongly masked: {r['keep_values_masked']}/{r['keep_values']}")
    print(f"Masked spans touching no PII: {r['false_positive_spans']}")
    print(f"Median detection time: {r['median_ms']:.1f} ms per sentence")
    print(f"{'type':15} {'protected':>10} {'label ok':>9}")
    for label, s in r["per_type"].items():
        print(f"{label:15} {s['protected']:>4}/{s['total']:<5} {s['type_ok']:>4}/{s['total']}")
    if r["leaks"]:
        print("Leaked:", "; ".join(f"#{i} {l} {v!r}" for i, l, v in r["leaks"]))
    if r["overmasked"]:
        print("Over-masked:", "; ".join(f"#{i} {v!r}" for i, v in r["overmasked"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=str(DEFAULT_MODULE))
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--hf", action="store_true", help="also evaluate the Hugging Face layer")
    ap.add_argument("--json", help="write results to this file")
    args = ap.parse_args()

    mod = load_module(args.module)
    cases = [json.loads(line) for line in open(args.data) if line.strip()]
    with contextlib.redirect_stdout(io.StringIO()):
        detector = mod.PIIDetector(use_huggingface=args.hf)

    configs = {"regex only": dict(use_regex=True, use_spacy=False, use_hf=False)}
    if detector.spacy_available:
        configs["regex + spaCy"] = dict(use_regex=True, use_spacy=True, use_hf=False)
    if args.hf and detector.hf_available:
        configs["regex + spaCy + BERT"] = dict(use_regex=True, use_spacy=True, use_hf=True)

    results = {}
    for name, kwargs in configs.items():
        with contextlib.redirect_stdout(io.StringIO()):
            detector.detect_pii("warm up John Smith", **kwargs)
            results[name] = evaluate(detector, cases, **kwargs)
        print_report(name, results[name])

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
