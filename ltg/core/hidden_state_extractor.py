from typing import List, Optional

import numpy as np
import torch

from ..utils.types import HiddenStateData, HiddenStateSpec, ModelMetadata


class HiddenStateExtractor:
    def __init__(self, spec: HiddenStateSpec, model_meta: ModelMetadata):
        self.spec = spec
        self.model_meta = model_meta
        self._layer_indices = self._compute_layer_indices()
        self._num_layers_to_extract = len(self._layer_indices)

    def _compute_layer_indices(self) -> List[int]:
        if self.spec.layers is not None:
            return self.spec.layers
        
        if self.spec.layer_mode == "last":
            return [self.model_meta.n_layers - 1]
        elif self.spec.layer_mode == "subset":
            step = max(1, self.model_meta.n_layers // 8)
            return list(range(0, self.model_meta.n_layers, step))
        else:
            return list(range(self.model_meta.n_layers))

    def _zeros_lh(self, dtype=np.float32) -> np.ndarray:
        return np.zeros((self._num_layers_to_extract, self.model_meta.hidden_dim), dtype=dtype)

    def extract_from_generation(
        self,
        generation_result,
        prompt_last_vectors: Optional[List[torch.Tensor]],
        keep_indices: Optional[List[int]] = None,
    ) -> HiddenStateData:
        hidden_states = generation_result.hidden_states
        generated_length = generation_result.generated_length

        if keep_indices is None:
            keep_indices = list(range(generated_length))

        per_token_states = None
        if self.spec.need_per_token and generated_length > 0 and keep_indices:
            per_token_states = self._extract_per_token_states(hidden_states, keep_indices, generated_length)

        if self.spec.need_mean:
            if per_token_states is not None:
                mean_states = per_token_states.mean(axis=0, dtype=np.float32)
            else:
                mean_states = self._compute_mean_states(hidden_states, keep_indices)
        else:
            mean_states = self._zeros_lh(np.float32)

        prompt_final_state = self._extract_prompt_final_state(prompt_last_vectors)

        return HiddenStateData(
            per_token_states=per_token_states,
            mean_states=mean_states,
            prompt_final_state=prompt_final_state,
            response_token_count=len(keep_indices),
        )

    def _extract_per_token_states(self, hidden_states: List, keep_indices: List[int], generated_length: int) -> Optional[np.ndarray]:
        if not hidden_states or not keep_indices:
            return None

        if len(hidden_states) < generated_length:
            raise RuntimeError(
                f"Hidden states length {len(hidden_states)} < generated_length {generated_length}. "
                f"This should not happen if generation succeeded."
            )

        max_keep_idx = max(keep_indices) if keep_indices else 0
        if max_keep_idx >= len(hidden_states):
            raise RuntimeError(
                f"Max keep index {max_keep_idx} >= hidden states length {len(hidden_states)}. "
                f"This indicates a token indexing error."
            )

        H = self.model_meta.hidden_dim
        L = self._num_layers_to_extract
        out = np.zeros((len(keep_indices), L, H), dtype=np.float16)

        for out_i, step_i in enumerate(keep_indices):
            step_states = hidden_states[step_i]
            
            layer_tensors = []
            for extract_idx, layer_idx in enumerate(self._layer_indices):
                if layer_idx >= len(step_states):
                    layer_tensors.append(torch.zeros(H, dtype=torch.float16))
                    continue
                hs = step_states[layer_idx]
                if hs.dim() == 3:
                    vec = hs[0, -1, :]
                elif hs.dim() == 2:
                    vec = hs[-1, :]
                else:
                    vec = hs[0, :]
                layer_tensors.append(vec.to(torch.float16))
            
            stacked = torch.stack(layer_tensors, dim=0)
            out[out_i] = stacked.cpu().numpy()
            
        return out

    def _compute_mean_states(self, hidden_states: List, keep_indices: List[int]) -> np.ndarray:
        if not hidden_states or not keep_indices:
            return self._zeros_lh(np.float32)

        H = self.model_meta.hidden_dim

        means = np.zeros((self._num_layers_to_extract, H), dtype=np.float32)
        count = 0

        for step_i in keep_indices:
            if step_i >= len(hidden_states):
                continue
            step_states = hidden_states[step_i]
            count += 1
            for extract_idx, layer_idx in enumerate(self._layer_indices):
                if layer_idx >= len(step_states):
                    continue
                hs = step_states[layer_idx]
                if hs.dim() == 3:
                    v = hs[0, -1, :].to(torch.float32).cpu().numpy()
                elif hs.dim() == 2:
                    v = hs[-1, :].to(torch.float32).cpu().numpy()
                else:
                    v = hs[0, :].to(torch.float32).cpu().numpy()
                means[extract_idx] += (v - means[extract_idx]) / count

        return means

    def _extract_prompt_final_state(self, prompt_last_vectors: Optional[List[torch.Tensor]]) -> np.ndarray:
        if not prompt_last_vectors:
            return self._zeros_lh(np.float32)

        layer_vecs = []
        for layer_idx in self._layer_indices:
            if layer_idx >= len(prompt_last_vectors):
                layer_vecs.append(np.zeros(self.model_meta.hidden_dim, dtype=np.float32))
                continue
            
            t = prompt_last_vectors[layer_idx]
            if t.dim() == 3:
                v = t[0, -1, :].float().cpu().numpy()
            elif t.dim() == 2:
                v = t[-1, :].float().cpu().numpy()
            else:
                v = t.float().cpu().numpy()
            layer_vecs.append(v)

        return np.stack(layer_vecs, axis=0).astype(np.float32)