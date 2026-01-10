from dataclasses import dataclass
from typing import Optional, Dict, List, Any
import pandas as pd
import numpy as np

from .types import TokenSpan, SpanSet
from .parse import parse_span, parse_span_list


@dataclass(frozen=True)
class SpanVariantSpec:
    name: str
    kind: str
    k: Optional[int] = None

    def __str__(self) -> str:
        if self.k is not None:
            return f"{self.name}(k={self.k})"
        return self.name


STANDARD_VARIANTS = [
    SpanVariantSpec("full", "full"),
    SpanVariantSpec("answer", "answer"),
    SpanVariantSpec("outside_answer", "outside_answer"),
    SpanVariantSpec("before_answer", "before_answer"),
    SpanVariantSpec("after_answer", "after_answer"),
    SpanVariantSpec("hall", "hall"),
    SpanVariantSpec("non_hall", "non_hall"),
    SpanVariantSpec("hall_in_answer", "hall_in_answer"),
    SpanVariantSpec("hall_outside_answer", "hall_outside_answer"),
]


def build_variant_spanset(
    variant: SpanVariantSpec,
    token_length: int,
    answer_span: Optional[SpanSet],
    hall_spans: Optional[SpanSet],
) -> SpanSet:
    full = SpanSet.full(token_length)

    if variant.kind == "full":
        return full

    if variant.kind == "answer":
        if answer_span is None or answer_span.is_empty():
            return SpanSet.empty()
        return answer_span.normalize(token_length)

    if variant.kind == "outside_answer":
        if answer_span is None or answer_span.is_empty():
            return full
        return answer_span.complement(token_length)

    if variant.kind == "before_answer":
        if answer_span is None or answer_span.is_empty():
            return SpanSet.empty()
        first_start = min(s.start for s in answer_span.spans)
        return SpanSet([TokenSpan(0, first_start)]) if first_start > 0 else SpanSet.empty()

    if variant.kind == "after_answer":
        if answer_span is None or answer_span.is_empty():
            return SpanSet.empty()
        last_end = max(s.end for s in answer_span.spans)
        return SpanSet([TokenSpan(last_end, token_length)]) if last_end < token_length else SpanSet.empty()

    if variant.kind == "hall":
        if hall_spans is None or hall_spans.is_empty():
            return SpanSet.empty()
        return hall_spans.normalize(token_length)

    if variant.kind == "non_hall":
        if hall_spans is None or hall_spans.is_empty():
            return full
        return hall_spans.complement(token_length)

    if variant.kind == "hall_in_answer":
        if hall_spans is None or hall_spans.is_empty():
            return SpanSet.empty()
        if answer_span is None or answer_span.is_empty():
            return SpanSet.empty()
        return hall_spans.intersect(answer_span).normalize(token_length)

    if variant.kind == "hall_outside_answer":
        if hall_spans is None or hall_spans.is_empty():
            return SpanSet.empty()
        if answer_span is None or answer_span.is_empty():
            return hall_spans.normalize(token_length)
        outside = answer_span.complement(token_length)
        return hall_spans.intersect(outside).normalize(token_length)

    if variant.kind == "first_k":
        k = variant.k if variant.k is not None else 10
        return full.first_k(k)

    if variant.kind == "last_k":
        k = variant.k if variant.k is not None else 10
        return full.last_k(k)

    return SpanSet.empty()


def build_variant_spansets(
    variants: List[SpanVariantSpec],
    token_length: int,
    answer_span: Optional[SpanSet],
    hall_spans: Optional[SpanSet],
) -> Dict[str, SpanSet]:
    result = {}
    for v in variants:
        result[v.name] = build_variant_spanset(v, token_length, answer_span, hall_spans)
    return result


def parse_spans_from_row(
    row: dict,
    inclusive_end: bool = False,
    answer_col: str = "answer_span_tok",
    hall_col: str = "hallucination_spans_tok",
) -> tuple:
    answer_raw = row.get(answer_col)
    hall_raw = row.get(hall_col)

    answer_span = None
    if answer_raw is not None:
        parsed = parse_span(answer_raw, inclusive_end)
        if parsed is not None:
            answer_span = SpanSet([parsed])

    hall_spans = None
    if hall_raw is not None:
        hall_spans = parse_span_list(hall_raw, inclusive_end)
        if hall_spans.is_empty():
            hall_spans = None

    return answer_span, hall_spans


def build_all_variant_spansets_for_df(
    df: pd.DataFrame,
    token_lengths: np.ndarray,
    variants: List[SpanVariantSpec],
    inclusive_end: bool = False,
    answer_col: str = "answer_span_tok",
    hall_col: str = "hallucination_spans_tok",
) -> Dict[str, List[SpanSet]]:
    n = len(df)
    result = {v.name: [] for v in variants}

    for i, (_, row) in enumerate(df.iterrows()):
        token_len = int(token_lengths[i])
        answer_span, hall_spans = parse_spans_from_row(
            row.to_dict(),
            inclusive_end=inclusive_end,
            answer_col=answer_col,
            hall_col=hall_col,
        )

        variant_spansets = build_variant_spansets(variants, token_len, answer_span, hall_spans)

        for v in variants:
            result[v.name].append(variant_spansets[v.name])

    return result


def get_variant_by_name(name: str) -> Optional[SpanVariantSpec]:
    for v in STANDARD_VARIANTS:
        if v.name == name:
            return v
    return None


def create_variant_specs(names: List[str]) -> List[SpanVariantSpec]:
    specs = []
    for name in names:
        v = get_variant_by_name(name)
        if v is not None:
            specs.append(v)
        else:
            if name.startswith("first_"):
                try:
                    k = int(name.split("_")[1])
                    specs.append(SpanVariantSpec(name, "first_k", k=k))
                except (ValueError, IndexError):
                    pass
            elif name.startswith("last_"):
                try:
                    k = int(name.split("_")[1])
                    specs.append(SpanVariantSpec(name, "last_k", k=k))
                except (ValueError, IndexError):
                    pass
    return specs