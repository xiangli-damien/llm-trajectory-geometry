from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from .types import SpanSet
from .parse import parse_span, parse_span_list, validate_span, validate_span_set


@dataclass
class SpanQuality:
    n_samples: int
    n_has_answer_span: int
    n_has_hall_span: int
    n_oob_answer_span: int
    n_oob_hall_span: int
    n_empty_answer_span: int
    n_empty_hall_span: int
    mean_answer_span_len: float
    mean_hall_span_len: float
    mean_hall_span_count: float
    answer_span_coverage: float
    hall_span_coverage: float
    n_hall_in_answer: int
    n_hall_outside_answer: int

    def to_dict(self) -> Dict:
        return asdict(self)


def compute_span_quality(
    df: pd.DataFrame,
    token_lengths: np.ndarray,
    inclusive_end: bool = False,
    answer_col: str = "answer_span_tok",
    hall_col: str = "hallucination_spans_tok",
) -> SpanQuality:
    n_samples = len(df)

    n_has_answer = 0
    n_has_hall = 0
    n_oob_answer = 0
    n_oob_hall = 0
    n_empty_answer = 0
    n_empty_hall = 0

    answer_lens = []
    hall_lens = []
    hall_counts = []
    answer_coverages = []
    hall_coverages = []

    n_hall_in_answer = 0
    n_hall_outside = 0

    for i, (_, row) in enumerate(df.iterrows()):
        token_len = int(token_lengths[i])

        answer_raw = row.get(answer_col)
        hall_raw = row.get(hall_col)

        answer_span = None
        if answer_raw is not None:
            parsed = parse_span(answer_raw, inclusive_end)
            if parsed is not None:
                answer_span = SpanSet([parsed])
                n_has_answer += 1

                valid, reason = validate_span(parsed, token_len)
                if not valid:
                    if reason == "out_of_bounds":
                        n_oob_answer += 1
                    elif reason == "empty_span":
                        n_empty_answer += 1
                else:
                    clamped = parsed.clamp(token_len)
                    answer_lens.append(clamped.length())
                    if token_len > 0:
                        answer_coverages.append(clamped.length() / token_len)

        hall_spans = None
        if hall_raw is not None:
            hall_spans = parse_span_list(hall_raw, inclusive_end)
            if not hall_spans.is_empty():
                n_has_hall += 1
                hall_counts.append(len(hall_spans.spans))

                valid, issues = validate_span_set(hall_spans, token_len)
                if not valid:
                    for issue in issues:
                        if "out_of_bounds" in issue:
                            n_oob_hall += 1
                            break
                    for issue in issues:
                        if "empty_span" in issue:
                            n_empty_hall += 1
                            break

                normalized = hall_spans.normalize(token_len, merge=True)
                if not normalized.is_empty():
                    hall_lens.append(normalized.total_length())
                    if token_len > 0:
                        hall_coverages.append(normalized.total_length() / token_len)

                if answer_span is not None and not answer_span.is_empty():
                    intersection = hall_spans.intersect(answer_span)
                    if not intersection.is_empty():
                        n_hall_in_answer += 1

                    outside = answer_span.complement(token_len)
                    hall_outside = hall_spans.intersect(outside)
                    if not hall_outside.is_empty():
                        n_hall_outside += 1

    return SpanQuality(
        n_samples=n_samples,
        n_has_answer_span=n_has_answer,
        n_has_hall_span=n_has_hall,
        n_oob_answer_span=n_oob_answer,
        n_oob_hall_span=n_oob_hall,
        n_empty_answer_span=n_empty_answer,
        n_empty_hall_span=n_empty_hall,
        mean_answer_span_len=float(np.mean(answer_lens)) if answer_lens else 0.0,
        mean_hall_span_len=float(np.mean(hall_lens)) if hall_lens else 0.0,
        mean_hall_span_count=float(np.mean(hall_counts)) if hall_counts else 0.0,
        answer_span_coverage=float(np.mean(answer_coverages)) if answer_coverages else 0.0,
        hall_span_coverage=float(np.mean(hall_coverages)) if hall_coverages else 0.0,
        n_hall_in_answer=n_hall_in_answer,
        n_hall_outside_answer=n_hall_outside,
    )


def compute_span_stats_per_sample(
    df: pd.DataFrame,
    token_lengths: np.ndarray,
    inclusive_end: bool = False,
    answer_col: str = "answer_span_tok",
    hall_col: str = "hallucination_spans_tok",
) -> pd.DataFrame:
    records = []

    for i, (idx, row) in enumerate(df.iterrows()):
        token_len = int(token_lengths[i])

        answer_raw = row.get(answer_col)
        hall_raw = row.get(hall_col)

        has_answer = False
        answer_len = 0
        answer_start = -1
        answer_end = -1
        answer_oob = False

        if answer_raw is not None:
            parsed = parse_span(answer_raw, inclusive_end)
            if parsed is not None:
                has_answer = True
                answer_start = parsed.start
                answer_end = parsed.end
                valid, reason = validate_span(parsed, token_len)
                if valid:
                    answer_len = parsed.length()
                else:
                    answer_oob = reason == "out_of_bounds"

        has_hall = False
        hall_count = 0
        hall_total_len = 0
        hall_oob = False

        if hall_raw is not None:
            hall_spans = parse_span_list(hall_raw, inclusive_end)
            if not hall_spans.is_empty():
                has_hall = True
                hall_count = len(hall_spans.spans)
                valid, issues = validate_span_set(hall_spans, token_len)
                if not valid:
                    for issue in issues:
                        if "out_of_bounds" in issue:
                            hall_oob = True
                            break

                normalized = hall_spans.normalize(token_len, merge=True)
                hall_total_len = normalized.total_length()

        records.append({
            "df_index": idx,
            "token_length": token_len,
            "has_answer_span": has_answer,
            "answer_span_len": answer_len,
            "answer_span_start": answer_start,
            "answer_span_end": answer_end,
            "answer_span_oob": answer_oob,
            "has_hall_spans": has_hall,
            "hall_span_count": hall_count,
            "hall_total_len": hall_total_len,
            "hall_span_oob": hall_oob,
        })

    return pd.DataFrame(records)