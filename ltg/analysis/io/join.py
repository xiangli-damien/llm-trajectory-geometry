import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple


def build_sample_mapping(sample_indices: np.ndarray, sample_status: Optional[np.ndarray] = None) -> Dict[int, int]:
    mapping = {}
    n = len(sample_indices)

    if sample_status is not None:
        for zarr_row in range(n):
            sample_idx = int(sample_indices[zarr_row])
            status = int(sample_status[zarr_row])
            if status == 1 and sample_idx >= 0:
                mapping[sample_idx] = zarr_row
    else:
        for zarr_row in range(n):
            sample_idx = int(sample_indices[zarr_row])
            if sample_idx >= 0:
                mapping[sample_idx] = zarr_row

    return mapping


def build_sample_mapping_from_ptr(ptr: np.ndarray, n_samples: int) -> Dict[int, int]:
    mapping = {}
    for zarr_row in range(n_samples):
        a = int(ptr[zarr_row])
        b = int(ptr[zarr_row + 1])
        if b > a:
            mapping[zarr_row] = zarr_row
    return mapping


def join_frames(
    records: pd.DataFrame,
    judge: Optional[pd.DataFrame] = None,
    sample_mapping: Optional[Dict[int, int]] = None,
) -> pd.DataFrame:
    df = records.copy()

    if judge is not None and len(judge) > 0:
        join_cols = []
        for c in ["sample_index", "model", "dataset", "language"]:
            if c in df.columns and c in judge.columns:
                join_cols.append(c)

        if not join_cols:
            if "sample_index" in df.columns and "sample_index" in judge.columns:
                join_cols = ["sample_index"]

        if join_cols:
            judge_cols = list(judge.columns)
            for c in join_cols:
                if c in judge_cols:
                    judge_cols.remove(c)

            overlap = set(df.columns) & set(judge_cols)
            if overlap:
                rename_map = {c: f"judge_{c}" for c in overlap}
                judge = judge.rename(columns=rename_map)
                judge_cols = [rename_map.get(c, c) for c in judge_cols]

            df = df.merge(judge[join_cols + judge_cols], on=join_cols, how="left")

    if sample_mapping is not None:
        if "sample_index" in df.columns:
            df["zarr_row"] = df["sample_index"].map(sample_mapping)
        elif "sample_id" in df.columns:
            df["zarr_row"] = df["sample_id"].map(sample_mapping)
        else:
            df["zarr_row"] = np.nan

        df = df.dropna(subset=["zarr_row"])
        df["zarr_row"] = df["zarr_row"].astype(np.int64)

    return df


def align_records_to_zarr(
    records: pd.DataFrame,
    n_zarr_samples: int,
    ptr: Optional[np.ndarray] = None,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if "sample_index" not in records.columns:
        raise ValueError("records must have sample_index column")

    sample_indices = records["sample_index"].values
    unique_indices = np.unique(sample_indices)

    valid_mask = unique_indices < n_zarr_samples
    if ptr is not None:
        for i, idx in enumerate(unique_indices):
            if idx >= n_zarr_samples:
                valid_mask[i] = False
            else:
                a = int(ptr[idx])
                b = int(ptr[idx + 1])
                if b <= a:
                    valid_mask[i] = False

    valid_indices = set(unique_indices[valid_mask].tolist())
    df = records[records["sample_index"].isin(valid_indices)].copy()
    df["zarr_row"] = df["sample_index"].astype(np.int64)

    row_indices = df["zarr_row"].values.astype(np.int64)

    if "parser_is_correct" in df.columns:
        labels = df["parser_is_correct"].fillna(False).astype(int).values
    elif "is_correct" in df.columns:
        labels = df["is_correct"].fillna(False).astype(int).values
    else:
        labels = np.zeros(len(df), dtype=np.int32)

    return df, row_indices, labels


def merge_judge_results(
    analysis_df: pd.DataFrame,
    judge: pd.DataFrame,
) -> pd.DataFrame:
    if len(judge) == 0:
        return analysis_df

    join_cols = []
    for c in ["sample_index", "model", "dataset", "language"]:
        if c in analysis_df.columns and c in judge.columns:
            join_cols.append(c)

    if not join_cols:
        return analysis_df

    judge_only_cols = [c for c in judge.columns if c not in join_cols]

    overlap = set(analysis_df.columns) & set(judge_only_cols)
    rename_map = {}
    for c in overlap:
        rename_map[c] = f"judge_{c}"

    judge_renamed = judge.rename(columns=rename_map)
    judge_only_cols = [rename_map.get(c, c) for c in judge_only_cols]

    merged = analysis_df.merge(
        judge_renamed[join_cols + judge_only_cols],
        on=join_cols,
        how="left",
    )

    return merged