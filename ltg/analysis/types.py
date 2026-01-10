from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from enum import Enum
from pathlib import Path
import numpy as np


class DataMode(Enum):
    STATE_MEAN = "state_mean"
    STATE_PROMPT_LAST = "state_prompt_last"
    TOKEN_STREAM = "token_stream"


class MetricDirection(Enum):
    HIGHER_BETTER = "higher_better"
    LOWER_BETTER = "lower_better"


@dataclass
class LayerSpec:
    drop_embedding: bool = False
    exclude_last_n: int = 0
    stride: int = 1
    use_layers: Optional[List[int]] = None
    layer_range: Optional[Tuple[int, int]] = None


@dataclass
class FilterSpec:
    require_in_zarr: bool = True
    exclude_truncated: bool = False
    min_answer_tokens: int = 0
    max_answer_tokens: Optional[int] = None
    exclude_extraction_failures: bool = False
    require_answer_span: bool = False
    require_hall_spans: bool = False
    verbose: bool = False


@dataclass
class RunConfig:
    run_dir: Path
    model: str
    dataset: str
    language: str = "en"


@dataclass
class RunInfo:
    n_samples: int
    n_correct: int
    n_incorrect: int
    accuracy: float
    n_layers: int
    hidden_dim: int
    model: str
    dataset: str
    language: str
    n_filtered: int = 0


@dataclass
class RunData:
    arrays: Dict[str, Any]
    metadata: Any = None
    outputs: Any = None
    judge: Any = None
    correct_indices: Optional[np.ndarray] = None
    incorrect_indices: Optional[np.ndarray] = None
    info: Optional[RunInfo] = None
    labels: Optional[np.ndarray] = None
    row_indices: Optional[np.ndarray] = None
    analysis_df: Any = None