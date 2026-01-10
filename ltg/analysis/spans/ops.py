from typing import List
from .types import TokenSpan, SpanSet


def union_spans(spans: List[SpanSet]) -> SpanSet:
    if not spans:
        return SpanSet([])

    all_spans = []
    for ss in spans:
        all_spans.extend(ss.spans)

    if not all_spans:
        return SpanSet([])

    sorted_spans = sorted(all_spans, key=lambda s: (s.start, s.end))
    merged = []
    current = sorted_spans[0]

    for s in sorted_spans[1:]:
        if s.start <= current.end:
            current = TokenSpan(current.start, max(current.end, s.end))
        else:
            merged.append(current)
            current = s

    merged.append(current)
    return SpanSet(merged)


def complement_spans(spanset: SpanSet, max_length: int) -> SpanSet:
    return spanset.complement(max_length)


def intersect_spans(spans: List[SpanSet]) -> SpanSet:
    if not spans:
        return SpanSet([])

    if len(spans) == 1:
        return spans[0]

    result = spans[0]
    for ss in spans[1:]:
        result = result.intersect(ss)
        if result.is_empty():
            return SpanSet([])

    return result


def subtract_spans(base: SpanSet, to_remove: SpanSet) -> SpanSet:
    return base.subtract(to_remove)


def span_coverage(spanset: SpanSet, max_length: int) -> float:
    if max_length <= 0:
        return 0.0

    normalized = spanset.normalize(max_length, merge=True)
    return normalized.total_length() / max_length


def span_overlap_ratio(s1: SpanSet, s2: SpanSet) -> float:
    if s1.is_empty() or s2.is_empty():
        return 0.0

    intersection = s1.intersect(s2)
    union = s1.union(s2)

    if union.is_empty():
        return 0.0

    return intersection.total_length() / union.total_length()


def spans_before(spanset: SpanSet, point: int) -> SpanSet:
    return spanset.before(point)


def spans_after(spanset: SpanSet, point: int) -> SpanSet:
    return spanset.after(point)


def get_span_bounds(spanset: SpanSet) -> tuple:
    if spanset.is_empty():
        return (0, 0)

    min_start = min(s.start for s in spanset.spans)
    max_end = max(s.end for s in spanset.spans)
    return (min_start, max_end)


def split_at_point(spanset: SpanSet, point: int) -> tuple:
    before = spanset.before(point)
    after = spanset.after(point)
    return before, after