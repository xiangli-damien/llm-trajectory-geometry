from dataclasses import dataclass
from typing import Any, Optional, List
import numpy as np

from ..io.zarr_io import ZarrArrays


@dataclass
class TokenStore:
    tok_values: Any
    tok_ptr: np.ndarray
    n_samples: int
    n_layers: int
    hidden_dim: int

    @classmethod
    def from_zarr(cls, zarr_arrays: ZarrArrays) -> "TokenStore":
        if zarr_arrays.answer_tok_values is None:
            raise ValueError("answer_tok_values not available in zarr")
        if zarr_arrays.answer_tok_ptr is None:
            raise ValueError("answer_tok_ptr not available in zarr")

        return cls(
            tok_values=zarr_arrays.answer_tok_values,
            tok_ptr=zarr_arrays.answer_tok_ptr,
            n_samples=zarr_arrays.n_samples,
            n_layers=zarr_arrays.n_layers,
            hidden_dim=zarr_arrays.hidden_dim,
        )

    def token_len(self, row: int) -> int:
        if row < 0 or row >= self.n_samples:
            return 0
        a = int(self.tok_ptr[row])
        b = int(self.tok_ptr[row + 1])
        return max(0, b - a)

    def get_range(self, row: int) -> tuple:
        if row < 0 or row >= self.n_samples:
            return (0, 0)
        a = int(self.tok_ptr[row])
        b = int(self.tok_ptr[row + 1])
        return (a, b)

    def read_block(self, row: int, start: int, end: int) -> np.ndarray:
        if row < 0 or row >= self.n_samples:
            return np.empty((0, self.n_layers, self.hidden_dim), dtype=np.float32)

        a0 = int(self.tok_ptr[row])
        b0 = int(self.tok_ptr[row + 1])
        token_len = b0 - a0

        if token_len <= 0:
            return np.empty((0, self.n_layers, self.hidden_dim), dtype=np.float32)

        start = max(0, min(start, token_len))
        end = max(start, min(end, token_len))

        if end <= start:
            return np.empty((0, self.n_layers, self.hidden_dim), dtype=np.float32)

        a = a0 + start
        b = a0 + end

        if hasattr(self.tok_values, "oindex"):
            data = self.tok_values.oindex[a:b]
        else:
            data = self.tok_values[a:b]

        return np.asarray(data, dtype=np.float32)

    def read_full(self, row: int) -> np.ndarray:
        token_len = self.token_len(row)
        if token_len <= 0:
            return np.empty((0, self.n_layers, self.hidden_dim), dtype=np.float32)
        return self.read_block(row, 0, token_len)

    def read_tokens(self, row: int, token_indices: List[int]) -> np.ndarray:
        if row < 0 or row >= self.n_samples:
            return np.empty((0, self.n_layers, self.hidden_dim), dtype=np.float32)

        a0 = int(self.tok_ptr[row])
        b0 = int(self.tok_ptr[row + 1])
        token_len = b0 - a0

        if token_len <= 0 or not token_indices:
            return np.empty((0, self.n_layers, self.hidden_dim), dtype=np.float32)

        valid_indices = [i for i in token_indices if 0 <= i < token_len]
        if not valid_indices:
            return np.empty((0, self.n_layers, self.hidden_dim), dtype=np.float32)

        global_indices = [a0 + i for i in valid_indices]

        if hasattr(self.tok_values, "oindex"):
            data = self.tok_values.oindex[global_indices]
        else:
            data = self.tok_values[global_indices]

        return np.asarray(data, dtype=np.float32)

    def compute_mean(self, row: int) -> np.ndarray:
        data = self.read_full(row)
        if data.shape[0] == 0:
            return np.full((self.n_layers, self.hidden_dim), np.nan, dtype=np.float32)
        return data.mean(axis=0).astype(np.float32)

    def compute_token_lengths(self, row_indices: np.ndarray) -> np.ndarray:
        lengths = np.zeros(len(row_indices), dtype=np.int32)
        for i, row in enumerate(row_indices):
            lengths[i] = self.token_len(int(row))
        return lengths