from dataclasses import dataclass
from typing import Any, Optional, Dict
from pathlib import Path
import json
import zarr
import numpy as np


@dataclass
class ZarrArrays:
    mean_answer_hs: Any
    prompt_last_hs: Optional[Any]
    answer_tok_values: Optional[Any]
    answer_tok_ptr: Optional[np.ndarray]
    answer_tok_ids: Optional[Any]
    sample_status: Optional[np.ndarray]
    n_samples: int
    n_layers: int
    hidden_dim: int
    layer_indices: Optional[np.ndarray]
    store_kind: str

    def has_token_stream(self) -> bool:
        return self.answer_tok_values is not None and self.answer_tok_ptr is not None

    def token_len(self, sample_idx: int) -> int:
        if self.answer_tok_ptr is None:
            return 0
        a = int(self.answer_tok_ptr[sample_idx])
        b = int(self.answer_tok_ptr[sample_idx + 1])
        return max(0, b - a)

    def get_token_range(self, sample_idx: int) -> tuple:
        if self.answer_tok_ptr is None:
            return (0, 0)
        a = int(self.answer_tok_ptr[sample_idx])
        b = int(self.answer_tok_ptr[sample_idx + 1])
        return (a, b)


def open_zarr_arrays(zarr_path: Path) -> ZarrArrays:
    if not zarr_path.exists():
        raise FileNotFoundError(f"Zarr path not found: {zarr_path}")

    store_kind = "dir"
    meta_path = zarr_path / "storage_meta.json"
    if meta_path.exists():
        with open(meta_path, "r") as f:
            meta = json.load(f)
            store_kind = meta.get("store_kind", "dir")

    if store_kind == "lmdb":
        try:
            from zarr import storage as zarr_storage
            lmdb_path = zarr_path / "arrays.lmdb"
            if lmdb_path.exists():
                store = zarr_storage.LMDBStore(str(lmdb_path), readonly=True)
            else:
                store = zarr.DirectoryStore(str(zarr_path))
        except Exception:
            store = zarr.DirectoryStore(str(zarr_path))
    else:
        store = zarr.DirectoryStore(str(zarr_path))

    zg = zarr.open_group(store=store, mode="r")

    mean_answer_hs = zg["mean_answer_hs"]
    n_samples = int(mean_answer_hs.shape[0])
    n_layers = int(mean_answer_hs.shape[1])
    hidden_dim = int(mean_answer_hs.shape[2])

    prompt_last_hs = zg.get("prompt_last_hs", None)

    answer_tok_values = zg.get("answer_tok_values", None)

    answer_tok_ptr = None
    if "answer_tok_ptr" in zg:
        answer_tok_ptr = np.asarray(zg["answer_tok_ptr"][:], dtype=np.int64)

    answer_tok_ids = zg.get("answer_tok_ids", None)

    sample_status = None
    if "sample_status" in zg:
        sample_status = np.asarray(zg["sample_status"][:], dtype=np.int8)

    layer_indices = None
    if "layer_indices" in zg.attrs:
        layer_indices = np.array(zg.attrs["layer_indices"], dtype=np.int32)

    return ZarrArrays(
        mean_answer_hs=mean_answer_hs,
        prompt_last_hs=prompt_last_hs,
        answer_tok_values=answer_tok_values,
        answer_tok_ptr=answer_tok_ptr,
        answer_tok_ids=answer_tok_ids,
        sample_status=sample_status,
        n_samples=n_samples,
        n_layers=n_layers,
        hidden_dim=hidden_dim,
        layer_indices=layer_indices,
        store_kind=store_kind,
    )


def load_mean_states(zarr_arrays: ZarrArrays, row_indices: np.ndarray) -> np.ndarray:
    arr = zarr_arrays.mean_answer_hs
    if hasattr(arr, "oindex"):
        states = arr.oindex[row_indices]
    else:
        states = arr[row_indices]
    return np.asarray(states, dtype=np.float32)


def load_prompt_last_states(zarr_arrays: ZarrArrays, row_indices: np.ndarray) -> np.ndarray:
    if zarr_arrays.prompt_last_hs is None:
        raise ValueError("prompt_last_hs not available in zarr")

    arr = zarr_arrays.prompt_last_hs
    if hasattr(arr, "oindex"):
        states = arr.oindex[row_indices]
    else:
        states = arr[row_indices]
    return np.asarray(states, dtype=np.float32)


def compute_token_lengths(zarr_arrays: ZarrArrays, row_indices: np.ndarray) -> np.ndarray:
    if zarr_arrays.answer_tok_ptr is None:
        return np.zeros(len(row_indices), dtype=np.int32)

    ptr = zarr_arrays.answer_tok_ptr
    lengths = np.zeros(len(row_indices), dtype=np.int32)
    for i, r in enumerate(row_indices):
        a = int(ptr[r])
        b = int(ptr[r + 1])
        lengths[i] = max(0, b - a)
    return lengths