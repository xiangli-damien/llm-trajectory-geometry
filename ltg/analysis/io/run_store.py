from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, Set
import numpy as np
import pandas as pd

from ..types import FilterSpec, RunConfig, RunInfo, RunData
from .run_paths import resolve_run_paths, RunPaths
from .parquet_io import read_parquet_dir, read_records, read_judge
from .zarr_io import open_zarr_arrays, ZarrArrays, compute_token_lengths
from .join import align_records_to_zarr, merge_judge_results
from .filters import apply_filters, get_valid_zarr_rows, compute_label_column


@dataclass
class RunStore:
    run_paths: RunPaths
    model: str
    dataset: str
    language: str

    records: pd.DataFrame
    judge: pd.DataFrame
    zarr_arrays: ZarrArrays

    analysis_df: pd.DataFrame
    row_indices: np.ndarray
    labels: np.ndarray
    token_lengths: np.ndarray

    info: RunInfo

    @classmethod
    def open(
        cls,
        run_dir: str | Path,
        model: str,
        dataset: str,
        language: str = "en",
        filter_spec: Optional[FilterSpec] = None,
        label_col: str = "is_correct",
    ) -> "RunStore":
        run_paths = resolve_run_paths(run_dir)

        zarr_path = run_paths.zarr_path(model, dataset, language)
        zarr_arrays = open_zarr_arrays(zarr_path)

        if run_paths.records_dir is not None:
            records = read_records(run_paths.records_dir, model, dataset, language)
        else:
            records = pd.DataFrame()

        if len(records) == 0:
            raise ValueError(f"No records found for {model}/{dataset}/{language}")

        if run_paths.judge_dir is not None:
            judge = read_judge(run_paths.judge_dir, model, dataset, language)
        else:
            judge = pd.DataFrame()

        analysis_df, row_indices, labels = align_records_to_zarr(
            records,
            zarr_arrays.n_samples,
            zarr_arrays.answer_tok_ptr,
        )

        if len(judge) > 0:
            analysis_df = merge_judge_results(analysis_df, judge)

        token_lengths = compute_token_lengths(zarr_arrays, row_indices)

        if filter_spec is not None:
            valid_zarr_rows = get_valid_zarr_rows(
                zarr_arrays.answer_tok_ptr,
                zarr_arrays.n_samples,
                zarr_arrays.sample_status,
            )

            analysis_df, filter_stats = apply_filters(
                analysis_df,
                filter_spec,
                valid_zarr_rows=valid_zarr_rows,
                token_lengths=token_lengths,
                row_indices=row_indices,
            )

            row_indices = analysis_df["zarr_row"].values.astype(np.int64)
            token_lengths = compute_token_lengths(zarr_arrays, row_indices)
        else:
            filter_stats = {"initial": len(analysis_df), "final": len(analysis_df), "filtered_out": 0}

        labels = compute_label_column(analysis_df, label_col)

        correct_mask = labels == 1
        incorrect_mask = labels == 0
        n_correct = int(np.sum(correct_mask))
        n_incorrect = int(np.sum(incorrect_mask))
        accuracy = float(np.mean(labels)) if len(labels) > 0 else 0.0

        info = RunInfo(
            n_samples=len(row_indices),
            n_correct=n_correct,
            n_incorrect=n_incorrect,
            accuracy=accuracy,
            n_layers=zarr_arrays.n_layers,
            hidden_dim=zarr_arrays.hidden_dim,
            model=model,
            dataset=dataset,
            language=language,
            n_filtered=filter_stats.get("filtered_out", 0),
        )

        return cls(
            run_paths=run_paths,
            model=model,
            dataset=dataset,
            language=language,
            records=records,
            judge=judge,
            zarr_arrays=zarr_arrays,
            analysis_df=analysis_df,
            row_indices=row_indices,
            labels=labels,
            token_lengths=token_lengths,
            info=info,
        )

    def load_mean_states(self, layer_indices: Optional[np.ndarray] = None) -> np.ndarray:
        arr = self.zarr_arrays.mean_answer_hs
        if hasattr(arr, "oindex"):
            states = arr.oindex[self.row_indices]
        else:
            states = arr[self.row_indices]
        states = np.asarray(states, dtype=np.float32)

        if layer_indices is not None:
            states = states[:, layer_indices, :]

        return states

    def load_prompt_last_states(self, layer_indices: Optional[np.ndarray] = None) -> np.ndarray:
        if self.zarr_arrays.prompt_last_hs is None:
            raise ValueError("prompt_last_hs not available")

        arr = self.zarr_arrays.prompt_last_hs
        if hasattr(arr, "oindex"):
            states = arr.oindex[self.row_indices]
        else:
            states = arr[self.row_indices]
        states = np.asarray(states, dtype=np.float32)

        if layer_indices is not None:
            states = states[:, layer_indices, :]

        return states

    def has_token_stream(self) -> bool:
        return self.zarr_arrays.has_token_stream()

    def get_token_store(self):
        from ..states.token_store import TokenStore
        return TokenStore.from_zarr(self.zarr_arrays)

    def has_judge(self) -> bool:
        return len(self.judge) > 0

    def get_correct_indices(self) -> np.ndarray:
        return self.row_indices[self.labels == 1]

    def get_incorrect_indices(self) -> np.ndarray:
        return self.row_indices[self.labels == 0]


def load_run_data(
    config: RunConfig,
    filter_spec: Optional[FilterSpec] = None,
    label_col: str = "is_correct",
) -> RunData:
    store = RunStore.open(
        run_dir=config.run_dir,
        model=config.model,
        dataset=config.dataset,
        language=config.language,
        filter_spec=filter_spec,
        label_col=label_col,
    )

    arrays = {
        "mean_answer_hs": store.zarr_arrays.mean_answer_hs,
        "prompt_last_hs": store.zarr_arrays.prompt_last_hs,
        "answer_tok_values": store.zarr_arrays.answer_tok_values,
        "answer_tok_ptr": store.zarr_arrays.answer_tok_ptr,
        "answer_tok_ids": store.zarr_arrays.answer_tok_ids,
    }

    return RunData(
        arrays=arrays,
        metadata=store.records,
        outputs=None,
        judge=store.judge,
        correct_indices=store.get_correct_indices(),
        incorrect_indices=store.get_incorrect_indices(),
        info=store.info,
        labels=store.labels,
        row_indices=store.row_indices,
        analysis_df=store.analysis_df,
    )