from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
STORAGE_ROOT = PROJECT_ROOT / "storage"
CONFIG_ROOT = PROJECT_ROOT / "configs"

__version__ = "0.1.0"

from .core import ModelManager, DataProcessor, HiddenStateExtractor
from .data import DatasetRegistry, PromptTemplateManager
from .storage import ZarrManager, ParquetManager
from .utils.types import SampleRecord, GenerationConfig, HiddenStateSpec, ProcessedSample, SampleStatus

__all__ = [
    "ModelManager",
    "DataProcessor",
    "HiddenStateExtractor",
    "DatasetRegistry",
    "PromptTemplateManager",
    "ZarrManager",
    "ParquetManager",
    "SampleRecord",
    "GenerationConfig",
    "HiddenStateSpec",
    "ProcessedSample",
    "SampleStatus",
]