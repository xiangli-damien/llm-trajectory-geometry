import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from ..utils.types import GenerationConfig, ModelMetadata


@dataclass
class GenerationResult:
    input_ids: torch.Tensor
    generated_tokens: torch.Tensor
    full_sequence: torch.Tensor
    input_length: int
    generated_length: int
    hidden_states: List[Tuple[torch.Tensor, ...]]
    scores: Optional[List[torch.Tensor]]
    finish_reason: str
    generated_token_ids_trimmed: List[int]
    keep_indices: List[int]


class ModelManager:
    def __init__(
        self,
        model_name: str,
        model_path: str,
        device_map: str = "auto",
        dtype: str = "auto",
        trust_remote_code: bool = True,
    ):
        self.model_name = model_name
        self.model_path = Path(model_path)
        self.device_map = device_map
        self.dtype = self._resolve_dtype(dtype)
        self.trust_remote_code = trust_remote_code

        self._model = None
        self._tokenizer = None
        self._config = None
        self._metadata = None
        self._output_scores = False
        self._terminator_ids: List[int] = []
        self._special_ids: Set[int] = set()

    def _resolve_dtype(self, dtype: str) -> torch.dtype:
        if dtype == "auto":
            if torch.cuda.is_available():
                return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return torch.float32
        return getattr(torch, dtype)

    def load_model(self) -> None:
        self._config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=self.trust_remote_code)

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            config=self._config,
            torch_dtype=self.dtype,
            device_map=self.device_map,
            trust_remote_code=self.trust_remote_code,
        )
        self._model.eval()

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=self.trust_remote_code)

        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        self._metadata = self._extract_metadata()
        self._metadata.n_layers = self._probe_hidden_state_layers()

        self._terminator_ids = self._get_termination_tokens()
        self._special_ids = set(getattr(self._tokenizer, "all_special_ids", []) or [])

        if hasattr(self._model, "generation_config"):
            try:
                self._model.generation_config.update(
                    return_dict_in_generate=True,
                    output_hidden_states=True,
                    output_scores=self._output_scores,
                    top_k=None,
                )
            except Exception:
                pass

    def set_output_scores(self, output_scores: bool) -> None:
        self._output_scores = bool(output_scores)
        if self._model and hasattr(self._model, "generation_config"):
            try:
                self._model.generation_config.output_scores = self._output_scores
            except Exception:
                pass

    def _extract_metadata(self) -> ModelMetadata:
        cfg = self._config
        n_layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", None) or getattr(cfg, "n_layers", None)
        n_layers_with_emb = int(n_layers + 1) if n_layers is not None else 0

        hidden_dim = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None) or getattr(cfg, "d_model", None)
        vocab_size = getattr(cfg, "vocab_size", None)
        model_type = getattr(cfg, "model_type", None)

        return ModelMetadata(
            model_name=self.model_name,
            n_layers=n_layers_with_emb,
            hidden_dim=int(hidden_dim),
            vocab_size=int(vocab_size),
            model_type=str(model_type),
        )

    def _probe_hidden_state_layers(self) -> int:
        try:
            tok = self._tokenizer("probe", return_tensors="pt")
            tok = {k: v.to(self.model.device) for k, v in tok.items()}
            with torch.inference_mode():
                out = self.model(**tok, output_hidden_states=True, use_cache=False, return_dict=True)
            hs = out.hidden_states
            if isinstance(hs, (list, tuple)):
                return len(hs)
        except Exception:
            pass

        cfg_layers = getattr(self._config, "num_hidden_layers", None) or getattr(self._config, "n_layer", None) or getattr(self._config, "n_layers", None) or 0
        return int(cfg_layers) + 1

    @property
    def model(self) -> AutoModelForCausalLM:
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self._model

    @property
    def tokenizer(self) -> AutoTokenizer:
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not loaded. Call load_model() first.")
        return self._tokenizer

    @property
    def metadata(self) -> ModelMetadata:
        if self._metadata is None:
            raise RuntimeError("Metadata not available. Call load_model() first.")
        return self._metadata

    @property
    def terminator_ids(self) -> Set[int]:
        return set(self._terminator_ids)

    @property
    def special_ids(self) -> Set[int]:
        return set(self._special_ids)

    def _get_termination_tokens(self) -> List[int]:
        terminators = [self.tokenizer.eos_token_id]
        for term in ["<|eot_id|>", "<|im_end|>", "</s>"]:
            try:
                tid = self.tokenizer.convert_tokens_to_ids(term)
                if tid is not None and tid not in terminators:
                    terminators.append(tid)
            except Exception:
                pass
        return terminators

    def generate_sequence(
        self,
        input_ids: torch.Tensor,
        gen_config: GenerationConfig,
        logits_processors: Optional[List[Any]] = None,
    ) -> GenerationResult:
        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

        sig = inspect.signature(self.model.generate)

        base_kwargs: Dict[str, Any] = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=int(gen_config.max_new_tokens),
            temperature=float(gen_config.temperature),
            top_p=float(gen_config.top_p),
            do_sample=bool(gen_config.do_sample),
            eos_token_id=self._terminator_ids,
            pad_token_id=self.tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=self._output_scores,
            output_hidden_states=True,
        )

        if logits_processors:
            from transformers.generation.logits_process import LogitsProcessorList

            base_kwargs["logits_processor"] = LogitsProcessorList(logits_processors)

        if "generation_config" in sig.parameters and hasattr(self.model, "generation_config"):
            base_kwargs["generation_config"] = self.model.generation_config

        if (not gen_config.do_sample) and "top_k" in sig.parameters:
            base_kwargs["top_k"] = None

        with torch.inference_mode():
            gen_output = self.model.generate(**base_kwargs)

        sequences = gen_output.sequences
        input_length = int(input_ids.shape[1])
        generated_length = int(sequences.shape[1] - input_length)

        generated_tokens = sequences[:, input_length:]
        hidden_states = gen_output.hidden_states

        if generated_length > 0 and (hidden_states is None or len(hidden_states) == 0):
            raise RuntimeError("Hidden states not returned by generate(). Check generation config.")

        scores = gen_output.scores if self._output_scores else None

        if hidden_states is not None and len(hidden_states) > 0:
            hidden_states = self._align_hidden_states(hidden_states, generated_length)

        gen_ids = generated_tokens[0].tolist()
        keep_indices: List[int] = []
        resp_ids: List[int] = []
        for i, tok_id in enumerate(gen_ids):
            if tok_id not in self._special_ids:
                keep_indices.append(i)
                resp_ids.append(tok_id)

        finish_reason = self._determine_finish_reason(generated_tokens, generated_length, gen_config.max_new_tokens, self._terminator_ids)

        return GenerationResult(
            input_ids=input_ids,
            generated_tokens=generated_tokens,
            full_sequence=sequences,
            input_length=input_length,
            generated_length=generated_length,
            hidden_states=hidden_states,
            scores=scores,
            finish_reason=finish_reason,
            generated_token_ids_trimmed=resp_ids,
            keep_indices=keep_indices,
        )

    def _align_hidden_states(self, hidden_states: List[Tuple[torch.Tensor, ...]], generated_length: int) -> List[Tuple[torch.Tensor, ...]]:
        if not hidden_states:
            return hidden_states
        
        hs_len = len(hidden_states)
        
        if hs_len == generated_length:
            return hidden_states
        elif hs_len == generated_length + 1:
            return hidden_states[1:]
        else:
            raise RuntimeError(
                f"Hidden states length {hs_len} does not match generated length {generated_length} "
                f"or generated_length+1. This indicates a model-specific issue that needs investigation."
            )

    def _determine_finish_reason(self, generated_tokens: torch.Tensor, generated_length: int, max_tokens: int, terminators: List[int]) -> str:
        if generated_length == 0:
            return "empty"
        last_token = int(generated_tokens[0, -1].item())
        if last_token in terminators:
            return "eos"
        if generated_length >= int(max_tokens):
            return "length"
        return "other"

    def apply_chat_template(self, messages: List[Dict[str, str]]) -> torch.Tensor:
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        text = "\n".join([m["content"] for m in messages])
        return self.tokenizer(text, return_tensors="pt").input_ids