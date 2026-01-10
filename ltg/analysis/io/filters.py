import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, Set
from ..types import FilterSpec


def apply_filters(
    df: pd.DataFrame,
    spec: FilterSpec,
    valid_zarr_rows: Optional[Set[int]] = None,
    token_lengths: Optional[np.ndarray] = None,
    row_indices: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    initial_count = len(df)
    stats = {"initial": initial_count}

    if spec.require_in_zarr and valid_zarr_rows is not None:
        if "zarr_row" in df.columns:
            before = len(df)
            df = df[df["zarr_row"].isin(valid_zarr_rows)]
            stats["not_in_zarr_removed"] = before - len(df)

    if spec.exclude_truncated and "finish_reason" in df.columns:
        before = len(df)
        df = df[df["finish_reason"] != "length"]
        stats["truncated_removed"] = before - len(df)

    if spec.exclude_extraction_failures:
        if "parser_extracted_answer" in df.columns:
            before = len(df)
            df = df[df["parser_extracted_answer"].notna()]
            df = df[df["parser_extracted_answer"].astype(str).str.strip() != ""]
            stats["extraction_failures_removed"] = before - len(df)

    if spec.min_answer_tokens > 0:
        if token_lengths is not None and row_indices is not None and "zarr_row" in df.columns:
            before = len(df)
            token_len_map = {int(r): int(t) for r, t in zip(row_indices, token_lengths)}
            df["_token_len"] = df["zarr_row"].map(token_len_map).fillna(-1).astype(int)
            df = df[df["_token_len"] >= spec.min_answer_tokens]
            df = df.drop(columns=["_token_len"])
            stats[f"below_{spec.min_answer_tokens}_tokens_removed"] = before - len(df)
        elif "response_len" in df.columns:
            before = len(df)
            df = df[df["response_len"] >= spec.min_answer_tokens]
            stats[f"below_{spec.min_answer_tokens}_tokens_removed"] = before - len(df)

    if spec.max_answer_tokens is not None:
        if token_lengths is not None and row_indices is not None and "zarr_row" in df.columns:
            before = len(df)
            token_len_map = {int(r): int(t) for r, t in zip(row_indices, token_lengths)}
            df["_token_len"] = df["zarr_row"].map(token_len_map).fillna(-1).astype(int)
            df = df[df["_token_len"] <= spec.max_answer_tokens]
            df = df.drop(columns=["_token_len"])
            stats[f"above_{spec.max_answer_tokens}_tokens_removed"] = before - len(df)
        elif "response_len" in df.columns:
            before = len(df)
            df = df[df["response_len"] <= spec.max_answer_tokens]
            stats[f"above_{spec.max_answer_tokens}_tokens_removed"] = before - len(df)

    if spec.require_answer_span:
        if "answer_span_tok" in df.columns:
            before = len(df)
            df = df[df["answer_span_tok"].notna()]
            stats["missing_answer_span_removed"] = before - len(df)

    if spec.require_hall_spans:
        if "hallucination_spans_tok" in df.columns:
            before = len(df)
            df = df[df["hallucination_spans_tok"].notna()]
            stats["missing_hall_spans_removed"] = before - len(df)

    stats["final"] = len(df)
    stats["filtered_out"] = initial_count - len(df)

    if spec.verbose:
        print(f"Filtering: {stats['final']}/{stats['initial']} samples kept")
        for k, v in stats.items():
            if "removed" in k and v > 0:
                print(f"  {k}: {v}")

    return df.copy(), stats


def get_valid_zarr_rows(
    ptr: np.ndarray,
    n_samples: int,
    sample_status: Optional[np.ndarray] = None,
) -> Set[int]:
    valid = set()
    for i in range(n_samples):
        a = int(ptr[i])
        b = int(ptr[i + 1])
        if b > a:
            if sample_status is not None:
                if sample_status[i] == 1:
                    valid.add(i)
            else:
                valid.add(i)
    return valid


def compute_label_column(df: pd.DataFrame, label_col: str = "is_correct") -> np.ndarray:
    if label_col in df.columns:
        return df[label_col].fillna(False).astype(int).values

    if label_col == "is_correct":
        if "parser_is_correct" in df.columns:
            return df["parser_is_correct"].fillna(False).astype(int).values
        if "judge_is_correct" in df.columns:
            return df["judge_is_correct"].fillna(False).astype(int).values

    if label_col == "has_hallucination":
        if "has_hallucination" in df.columns:
            return df["has_hallucination"].fillna(False).astype(int).values
        if "judge_has_hallucination" in df.columns:
            return df["judge_has_hallucination"].fillna(False).astype(int).values

    return np.zeros(len(df), dtype=np.int32)