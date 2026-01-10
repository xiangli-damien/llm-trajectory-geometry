from typing import List, Tuple, Optional
import numpy as np
from tqdm import tqdm

from ..spans.types import SpanSet
from .token_store import TokenStore


def aggregate_mean_over_spanset(
    store: TokenStore,
    row: int,
    spanset: SpanSet,
) -> Tuple[np.ndarray, int]:
    if spanset.is_empty():
        return np.full((store.n_layers, store.hidden_dim), np.nan, dtype=np.float32), 0

    total = None
    count = 0

    for span in spanset.spans:
        block = store.read_block(row, span.start, span.end)
        if block.shape[0] == 0:
            continue

        block_sum = block.sum(axis=0)
        if total is None:
            total = block_sum
        else:
            total = total + block_sum
        count += block.shape[0]

    if count == 0:
        return np.full((store.n_layers, store.hidden_dim), np.nan, dtype=np.float32), 0

    mean = (total / float(count)).astype(np.float32)
    return mean, count


def aggregate_states_for_variant(
    store: TokenStore,
    row_indices: np.ndarray,
    spansets: List[SpanSet],
    show_progress: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(row_indices)
    if n != len(spansets):
        raise ValueError(f"row_indices ({n}) and spansets ({len(spansets)}) must have same length")

    states = np.empty((n, store.n_layers, store.hidden_dim), dtype=np.float32)
    counts = np.zeros(n, dtype=np.int32)

    iterator = enumerate(zip(row_indices, spansets))
    if show_progress:
        iterator = tqdm(iterator, total=n, desc="Aggregating states")

    for i, (row, spanset) in iterator:
        mean, cnt = aggregate_mean_over_spanset(store, int(row), spanset)
        states[i] = mean
        counts[i] = cnt

    return states, counts


def aggregate_full_mean(
    store: TokenStore,
    row_indices: np.ndarray,
    show_progress: bool = False,
) -> np.ndarray:
    n = len(row_indices)
    states = np.empty((n, store.n_layers, store.hidden_dim), dtype=np.float32)

    iterator = enumerate(row_indices)
    if show_progress:
        iterator = tqdm(iterator, total=n, desc="Computing full mean")

    for i, row in iterator:
        states[i] = store.compute_mean(int(row))

    return states


def verify_full_mean_consistency(
    store: TokenStore,
    row_indices: np.ndarray,
    stored_mean_states: np.ndarray,
    tolerance: float = 1e-4,
) -> dict:
    n = len(row_indices)
    if stored_mean_states.shape[0] != n:
        raise ValueError("Mismatch in number of samples")

    max_abs_diff = 0.0
    mean_abs_diff = 0.0
    n_valid = 0
    n_mismatch = 0

    for i, row in enumerate(row_indices):
        computed = store.compute_mean(int(row))
        stored = stored_mean_states[i]

        if np.any(np.isnan(computed)) or np.any(np.isnan(stored)):
            continue

        diff = np.abs(computed - stored)
        sample_max = float(np.max(diff))
        sample_mean = float(np.mean(diff))

        max_abs_diff = max(max_abs_diff, sample_max)
        mean_abs_diff += sample_mean
        n_valid += 1

        if sample_max > tolerance:
            n_mismatch += 1

    if n_valid > 0:
        mean_abs_diff /= n_valid

    return {
        "n_samples": n,
        "n_valid": n_valid,
        "n_mismatch": n_mismatch,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "is_consistent": n_mismatch == 0,
    }


def compute_variant_token_counts(
    store: TokenStore,
    row_indices: np.ndarray,
    spansets: List[SpanSet],
) -> np.ndarray:
    n = len(row_indices)
    counts = np.zeros(n, dtype=np.int32)

    for i, (row, spanset) in enumerate(zip(row_indices, spansets)):
        total = 0
        token_len = store.token_len(int(row))

        for span in spanset.spans:
            start = max(0, min(span.start, token_len))
            end = max(start, min(span.end, token_len))
            total += end - start

        counts[i] = total

    return counts


def aggregate_weighted_mean(
    store: TokenStore,
    row: int,
    spanset: SpanSet,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    if spanset.is_empty():
        return np.full((store.n_layers, store.hidden_dim), np.nan, dtype=np.float32), 0

    all_blocks = []
    for span in spanset.spans:
        block = store.read_block(row, span.start, span.end)
        if block.shape[0] > 0:
            all_blocks.append(block)

    if not all_blocks:
        return np.full((store.n_layers, store.hidden_dim), np.nan, dtype=np.float32), 0

    full_block = np.concatenate(all_blocks, axis=0)
    count = full_block.shape[0]

    if weights is None:
        mean = full_block.mean(axis=0).astype(np.float32)
    else:
        if len(weights) != count:
            weights = np.ones(count, dtype=np.float32) / count
        else:
            weights = weights / (weights.sum() + 1e-12)

        mean = np.tensordot(weights, full_block, axes=([0], [0])).astype(np.float32)

    return mean, count