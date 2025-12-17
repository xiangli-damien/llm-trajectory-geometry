from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict, List, Optional

import numpy as np


class SampleStatus(IntEnum):
    UNPROCESSED = 0
    OK = 1
    SKIPPED = 2
    TIMEOUT = 3
    ERROR = 4


@dataclass
class SampleRecord:
    sample_id: int
    source_id: str
    question: str
    answer_gt: str
    dataset: str
    language: str = "en"
    answer_type: Optional[str] = None
    subcategory: Optional[str] = None
    meta: Optional[Dict[str, Any]] = None


@dataclass
class ModelMetadata:
    model_name: str
    n_layers: int
    hidden_dim: int
    vocab_size: int
    model_type: str


@dataclass
class GenerationConfig:
    max_new_tokens: int = 2048
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False


@dataclass
class HiddenStateSpec:
    need_per_token: bool = True
    need_mean: bool = True
    need_prompt_last: bool = True
    layers: Optional[List[int]] = None
    layer_mode: str = "all"


@dataclass
class GenerationMetrics:
    max_probability: float
    perplexity: float
    entropy: float


@dataclass
class HiddenStateData:
    per_token_states: Optional[np.ndarray]
    mean_states: np.ndarray
    prompt_final_state: np.ndarray
    response_token_count: int


@dataclass
class ProcessedSample:
    sample_id: int
    source_id: str
    prompt_text: str
    response_text_raw: str
    response_text_display: str
    response_token_ids: List[int]
    hidden_state_data: HiddenStateData
    generation_metrics: GenerationMetrics
    finish_reason: str
    prompt_length: int
    response_length: int
    dataset: str
    language: str
    question: str
    answer_gt: str
    model: str
    answer_type: Optional[str] = None
    meta: Optional[Dict[str, Any]] = None
    status: SampleStatus = SampleStatus.OK
    error_msg: Optional[str] = None

    parser_extracted_answer: Optional[str] = None
    parser_is_correct: Optional[bool] = None