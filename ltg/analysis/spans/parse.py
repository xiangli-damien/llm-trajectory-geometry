import json
import math
from typing import Any, Optional, List, Tuple
from .types import TokenSpan, SpanSet


def safe_json(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, (list, dict)):
        return x
    if isinstance(x, str):
        x = x.strip()
        if not x or x.lower() in ("none", "null", "nan"):
            return None
        try:
            return json.loads(x)
        except (json.JSONDecodeError, ValueError):
            return None
    return None


def parse_pair(x: Any) -> Optional[Tuple[int, int]]:
    if x is None:
        return None

    if isinstance(x, (list, tuple)) and len(x) >= 2:
        try:
            return (int(x[0]), int(x[1]))
        except (ValueError, TypeError):
            return None

    if isinstance(x, dict):
        if "start" in x and "end" in x:
            try:
                return (int(x["start"]), int(x["end"]))
            except (ValueError, TypeError):
                return None
        if "s" in x and "e" in x:
            try:
                return (int(x["s"]), int(x["e"]))
            except (ValueError, TypeError):
                return None

    if isinstance(x, str):
        x = x.strip()
        if x.startswith("(") and x.endswith(")"):
            x = x[1:-1]
        elif x.startswith("[") and x.endswith("]"):
            x = x[1:-1]

        parts = x.split(",")
        if len(parts) >= 2:
            try:
                return (int(parts[0].strip()), int(parts[1].strip()))
            except (ValueError, TypeError):
                return None

    return None


def parse_span(x: Any, inclusive_end: bool = False) -> Optional[TokenSpan]:
    parsed = safe_json(x)
    if parsed is None:
        parsed = x

    pair = parse_pair(parsed)
    if pair is None:
        return None

    start, end = pair
    if inclusive_end:
        end = end + 1

    if end <= start:
        return None

    return TokenSpan(start, end)


def parse_span_list(x: Any, inclusive_end: bool = False) -> SpanSet:
    parsed = safe_json(x)
    if parsed is None:
        return SpanSet([])

    if not isinstance(parsed, list):
        span = parse_span(parsed, inclusive_end)
        if span is not None:
            return SpanSet([span])
        return SpanSet([])

    if len(parsed) == 0:
        return SpanSet([])

    if len(parsed) == 2 and isinstance(parsed[0], (int, float)) and isinstance(parsed[1], (int, float)):
        span = parse_span(parsed, inclusive_end)
        if span is not None:
            return SpanSet([span])
        return SpanSet([])

    spans = []
    for item in parsed:
        span = parse_span(item, inclusive_end)
        if span is not None:
            spans.append(span)

    return SpanSet(spans)


def parse_hallucination_spans(x: Any, inclusive_end: bool = False) -> SpanSet:
    parsed = safe_json(x)
    if parsed is None:
        return SpanSet([])

    if isinstance(parsed, list):
        spans = []
        for item in parsed:
            if isinstance(item, dict) and "span" in item:
                span = parse_span(item["span"], inclusive_end)
            elif isinstance(item, (list, tuple)):
                span = parse_span(item, inclusive_end)
            elif isinstance(item, dict):
                span = parse_span(item, inclusive_end)
            else:
                span = None

            if span is not None:
                spans.append(span)

        return SpanSet(spans)

    return SpanSet([])


def validate_span(span: Optional[TokenSpan], max_length: int) -> Tuple[bool, str]:
    if span is None:
        return False, "span_is_none"

    if span.start < 0:
        return False, "negative_start"

    if span.end <= span.start:
        return False, "empty_span"

    if span.end > max_length:
        return False, "out_of_bounds"

    return True, "ok"


def validate_span_set(spanset: SpanSet, max_length: int) -> Tuple[bool, List[str]]:
    if spanset.is_empty():
        return True, []

    issues = []
    for i, span in enumerate(spanset.spans):
        valid, reason = validate_span(span, max_length)
        if not valid:
            issues.append(f"span_{i}_{reason}")

    return len(issues) == 0, issues