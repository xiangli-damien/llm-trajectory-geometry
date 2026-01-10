from typing import Optional, List, Tuple
import numpy as np

from ..types import LayerSpec


def normalize_bound(x: Optional[int], n: int, default: int) -> int:
    if x is None:
        return default
    if x < 0:
        x = n + x
    if x < 0:
        x = 0
    if x > n:
        x = n
    return x


def resolve_layer_indices(total_layers: int, spec: LayerSpec) -> np.ndarray:
    idx = np.arange(total_layers, dtype=np.int32)

    if spec.drop_embedding and total_layers > 0:
        idx = idx[1:]

    if spec.exclude_last_n > 0 and len(idx) > 0:
        idx = idx[: max(0, len(idx) - spec.exclude_last_n)]

    if spec.use_layers is not None:
        valid = [i for i in spec.use_layers if 0 <= i < total_layers]
        return np.array(valid, dtype=np.int32)

    if spec.layer_range is not None:
        start, end = spec.layer_range
        s = normalize_bound(start, total_layers, 0)
        e = normalize_bound(end, total_layers, total_layers)
        if e < s:
            e = s
        base = np.arange(total_layers, dtype=np.int32)
        mask = (base >= s) & (base < e)
        idx = base[mask]

    if spec.stride > 1 and len(idx) > 0:
        idx = idx[:: spec.stride]

    return idx.astype(np.int32)


def apply_layer_selection(states: np.ndarray, spec: LayerSpec) -> np.ndarray:
    n, l, h = states.shape
    sel = resolve_layer_indices(l, spec)
    return states[:, sel, :].astype(np.float32)


class LayerSelector:
    def __init__(self, spec: LayerSpec, total_layers: int):
        self.spec = spec
        self.total_layers = total_layers
        self.indices = resolve_layer_indices(total_layers, spec)
        self.n_selected = len(self.indices)

    def select(self, states: np.ndarray) -> np.ndarray:
        if states.shape[1] != self.total_layers:
            raise ValueError(
                f"Expected {self.total_layers} layers, got {states.shape[1]}"
            )
        return states[:, self.indices, :].astype(np.float32)

    def select_single(self, state: np.ndarray) -> np.ndarray:
        if state.ndim == 2:
            if state.shape[0] != self.total_layers:
                raise ValueError(
                    f"Expected {self.total_layers} layers, got {state.shape[0]}"
                )
            return state[self.indices, :].astype(np.float32)
        elif state.ndim == 3:
            return self.select(state)
        else:
            raise ValueError(f"Unexpected state dimensions: {state.ndim}")


def get_layer_subset(
    total_layers: int,
    mode: str = "all",
    last_k: Optional[int] = None,
    stride: Optional[int] = None,
) -> np.ndarray:
    if mode == "last_k" and last_k is not None:
        k = min(last_k, total_layers)
        return np.arange(total_layers - k, total_layers, dtype=np.int32)

    if mode == "stride" and stride is not None:
        return np.arange(0, total_layers, stride, dtype=np.int32)

    if mode == "first_half":
        return np.arange(0, total_layers // 2, dtype=np.int32)

    if mode == "second_half":
        return np.arange(total_layers // 2, total_layers, dtype=np.int32)

    return np.arange(total_layers, dtype=np.int32)