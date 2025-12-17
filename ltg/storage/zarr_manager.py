from pathlib import Path
from typing import List, Literal, Tuple

import numpy as np
import zarr
from numcodecs import Blosc

from ..utils.types import HiddenStateSpec, ModelMetadata, SampleStatus


class ZarrManager:
    def __init__(
        self,
        storage_path: Path,
        model_metadata: ModelMetadata,
        hidden_state_spec: HiddenStateSpec,
        n_samples_estimate: int,
        chunk_t: int = 128,
        store_kind: Literal["dir", "lmdb"] = "dir",
        mode: Literal["a", "r"] = "a",
    ):
        self.storage_path = Path(storage_path)
        self.model_metadata = model_metadata
        self.hidden_state_spec = hidden_state_spec
        self.n_samples_estimate = int(n_samples_estimate)
        self.chunk_t = int(chunk_t)
        self.store_kind = store_kind
        self.mode = mode

        self._store = None
        self._root = None
        self._arrays = {}
        self._current_tok_ptr = 0
        self._current_hs_ptr = 0

        self._layer_indices = self._compute_layer_indices()
        self._num_layers_to_extract = len(self._layer_indices)

        self._initialize_storage()

    def _compute_layer_indices(self) -> List[int]:
        if self.hidden_state_spec.layers is not None:
            return self.hidden_state_spec.layers
        
        if self.hidden_state_spec.layer_mode == "last":
            return [self.model_metadata.n_layers - 1]
        elif self.hidden_state_spec.layer_mode == "subset":
            step = max(1, self.model_metadata.n_layers // 8)
            return list(range(0, self.model_metadata.n_layers, step))
        else:
            return list(range(self.model_metadata.n_layers))

    def _initialize_storage(self) -> None:
        self.storage_path.mkdir(parents=True, exist_ok=True)

        actual_store_kind = self.store_kind
        if self.store_kind == "lmdb":
            try:
                import zarr.storage as zarr_storage

                if hasattr(zarr_storage, "LMDBStore"):
                    store_path = str(self.storage_path / "arrays.lmdb")
                    self._store = zarr_storage.LMDBStore(store_path, readonly=(self.mode == "r"))
                else:
                    print(f"Warning: LMDBStore not available in zarr, falling back to DirectoryStore")
                    actual_store_kind = "dir"
                    self._store = zarr.DirectoryStore(str(self.storage_path))
            except ImportError:
                print(f"Warning: lmdb module not installed, falling back to DirectoryStore")
                actual_store_kind = "dir"
                self._store = zarr.DirectoryStore(str(self.storage_path))
            except Exception as e:
                print(f"Warning: Failed to initialize LMDB store ({e}), falling back to DirectoryStore")
                actual_store_kind = "dir"
                self._store = zarr.DirectoryStore(str(self.storage_path))
        else:
            self._store = zarr.DirectoryStore(str(self.storage_path))

        self._root = zarr.open_group(store=self._store, mode=self.mode)

        if self.mode == "r":
            for key in self._root.keys():
                self._arrays[key] = self._root[key]
            return

        compressor = Blosc(cname="zstd", clevel=5)

        L = int(self._num_layers_to_extract)
        H = int(self.model_metadata.hidden_dim)

        self._arrays["sample_status"] = self._root.require_dataset(
            "sample_status",
            shape=(self.n_samples_estimate,),
            chunks=(min(4096, self.n_samples_estimate),),
            dtype="int8",
            fill_value=int(SampleStatus.UNPROCESSED),
        )

        if "answer_tok_ids" in self._root:
            self._arrays["answer_tok_ids"] = self._root["answer_tok_ids"]
            self._arrays["answer_tok_ptr"] = self._root["answer_tok_ptr"]
            self._current_tok_ptr = int(self._arrays["answer_tok_ids"].shape[0])
        else:
            self._arrays["answer_tok_ids"] = self._root.create_dataset(
                "answer_tok_ids",
                shape=(0,),
                chunks=(self.chunk_t * 16,),
                dtype="int32",
                compressor=compressor,
            )
            self._arrays["answer_tok_ptr"] = self._root.require_dataset(
                "answer_tok_ptr",
                shape=(self.n_samples_estimate + 1,),
                chunks=(min(4096, self.n_samples_estimate + 1),),
                dtype="int64",
                fill_value=0,
            )

        if self.hidden_state_spec.need_mean:
            self._arrays["mean_answer_hs"] = self._root.require_dataset(
                "mean_answer_hs",
                shape=(self.n_samples_estimate, L, H),
                chunks=(min(64, self.n_samples_estimate), L, H),
                dtype="float32",
                compressor=compressor,
            )

        if self.hidden_state_spec.need_prompt_last:
            self._arrays["prompt_last_hs"] = self._root.require_dataset(
                "prompt_last_hs",
                shape=(self.n_samples_estimate, L, H),
                chunks=(min(64, self.n_samples_estimate), L, H),
                dtype="float32",
                compressor=compressor,
            )

        if self.hidden_state_spec.need_per_token:
            if "answer_tok_values" in self._root:
                self._arrays["answer_tok_values"] = self._root["answer_tok_values"]
                self._current_hs_ptr = int(self._arrays["answer_tok_values"].shape[0])
            else:
                self._arrays["answer_tok_values"] = self._root.create_dataset(
                    "answer_tok_values",
                    shape=(0, L, H),
                    chunks=(self.chunk_t, L, H),
                    dtype="float16",
                    compressor=compressor,
                )

        self._root.attrs["store_kind"] = actual_store_kind
        self._root.attrs["layer_indices"] = self._layer_indices

    def get_resume_index(self) -> int:
        if "sample_status" not in self._arrays:
            return 0
        status = np.asarray(self._arrays["sample_status"][:], dtype=np.int8)
        unprocessed = np.where(status == int(SampleStatus.UNPROCESSED))[0]
        return int(unprocessed[0]) if unprocessed.size > 0 else int(status.shape[0])

    def save_sample(
        self,
        sample_idx: int,
        hidden_state_data,
        token_ids: List[int],
        status: SampleStatus = SampleStatus.OK,
    ) -> Tuple[int, int]:
        if self.mode == "r":
            raise RuntimeError("Cannot save in read-only mode")

        ptr_start = int(self._current_tok_ptr)

        if token_ids:
            cur = int(self._arrays["answer_tok_ids"].shape[0])
            new = cur + len(token_ids)
            self._arrays["answer_tok_ids"].resize(new)
            self._arrays["answer_tok_ids"][cur:new] = token_ids
            self._current_tok_ptr = new

        ptr_end = int(self._current_tok_ptr)

        self._arrays["answer_tok_ptr"][sample_idx] = ptr_start
        self._arrays["answer_tok_ptr"][sample_idx + 1] = ptr_end

        if self.hidden_state_spec.need_mean and "mean_answer_hs" in self._arrays:
            self._arrays["mean_answer_hs"][sample_idx] = hidden_state_data.mean_states

        if self.hidden_state_spec.need_prompt_last and "prompt_last_hs" in self._arrays:
            self._arrays["prompt_last_hs"][sample_idx] = hidden_state_data.prompt_final_state

        if (
            self.hidden_state_spec.need_per_token
            and "answer_tok_values" in self._arrays
            and hidden_state_data.per_token_states is not None
        ):
            cur = int(self._arrays["answer_tok_values"].shape[0])
            new = cur + int(hidden_state_data.response_token_count)
            L = int(self._num_layers_to_extract)
            H = int(self.model_metadata.hidden_dim)
            self._arrays["answer_tok_values"].resize((new, L, H))
            self._arrays["answer_tok_values"][cur:new] = hidden_state_data.per_token_states
            self._current_hs_ptr = new

            assert self._current_hs_ptr == self._current_tok_ptr, (
                f"Hidden state pointer {self._current_hs_ptr} != token pointer {self._current_tok_ptr}"
            )

        self._arrays["sample_status"][sample_idx] = int(status)
        return ptr_start, ptr_end

    def mark_empty(self, sample_idx: int, status: SampleStatus) -> Tuple[int, int]:
        if self.mode == "r":
            raise RuntimeError("Cannot mark empty in read-only mode")

        ptr = int(self._current_tok_ptr)
        self._arrays["answer_tok_ptr"][sample_idx] = ptr
        self._arrays["answer_tok_ptr"][sample_idx + 1] = ptr
        self._arrays["sample_status"][sample_idx] = int(status)
        return ptr, ptr

    def get_ptr(self, sample_idx: int) -> Tuple[int, int]:
        start = int(self._arrays["answer_tok_ptr"][sample_idx])
        end = int(self._arrays["answer_tok_ptr"][sample_idx + 1])
        return start, end

    def load_token_ids(self, sample_idx: int) -> np.ndarray:
        start, end = self.get_ptr(sample_idx)
        return np.asarray(self._arrays["answer_tok_ids"][start:end])

    def load_hidden_states(self, sample_idx: int) -> np.ndarray:
        if "answer_tok_values" not in self._arrays:
            raise ValueError("Per-token hidden states not stored")
        start, end = self.get_ptr(sample_idx)
        return np.asarray(self._arrays["answer_tok_values"][start:end])

    def finalize(self) -> None:
        if self.mode == "r":
            return

        self._arrays["answer_tok_ptr"][-1] = int(self._current_tok_ptr)

        if self.hidden_state_spec.need_per_token and "answer_tok_values" in self._arrays:
            assert self._arrays["answer_tok_values"].shape[0] == self._arrays["answer_tok_ids"].shape[0], (
                f"Hidden states shape {self._arrays['answer_tok_values'].shape[0]} "
                f"!= token ids shape {self._arrays['answer_tok_ids'].shape[0]}"
            )

        if hasattr(self._store, "close"):
            self._store.close()

    def validate(self) -> bool:
        if "answer_tok_ptr" not in self._arrays:
            return False
        
        ptrs = self._arrays["answer_tok_ptr"][:]
        for i in range(len(ptrs) - 1):
            if ptrs[i] > ptrs[i + 1]:
                print(f"Validation error: non-monotonic pointers at index {i}: {ptrs[i]} > {ptrs[i+1]}")
                return False
        
        return True