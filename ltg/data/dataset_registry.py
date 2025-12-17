from pathlib import Path
from typing import List, Optional

import jsonlines

from ..utils.types import SampleRecord


class DatasetRegistry:
    """
    Load datasets from jsonl. Expected file:
      <data_root>/<dataset_name>.jsonl

    Minimal per-line fields:
      - answer (or "answer_gt")
      - question (or "en" or "<language>")
    Optional:
      - id
      - context/passage/article -> mapped to meta["context"]
      - answer_type, subcategory, etc.
    """

    def __init__(self, data_root: Path):
        self.data_root = Path(data_root)

    def load_samples(
        self, dataset_name: str, language: str = "en", max_samples: Optional[int] = None
    ) -> List[SampleRecord]:
        file_path = self.data_root / f"{dataset_name}.jsonl"
        if not file_path.exists():
            raise ValueError(f"Dataset file not found: {file_path}")

        out: List[SampleRecord] = []
        with jsonlines.open(file_path) as reader:
            for idx, item in enumerate(reader):
                if max_samples and len(out) >= max_samples:
                    break

                rec = self._parse_sample(item=item, dataset=dataset_name, language=language, idx=idx)
                if rec is not None:
                    out.append(rec)

        return out

    def _parse_sample(
        self, item: dict, dataset: str, language: str, idx: int
    ) -> Optional[SampleRecord]:
        # language filter
        if "language" in item and item["language"] != language:
            return None

        # question resolve
        if language in item and isinstance(item.get(language), str):
            question = item[language]
        elif isinstance(item.get("question"), str):
            question = item["question"]
        elif isinstance(item.get("en"), str):
            question = item["en"]
        else:
            return None

        # answer resolve
        answer_gt = item.get("answer", None)
        if answer_gt is None:
            answer_gt = item.get("answer_gt", None)
        if answer_gt is None:
            return None
        answer_gt = str(answer_gt)
        if not answer_gt.strip():
            return None

        source_id = str(item.get("id", idx))

        meta = {}
        # unify context fields
        if "context" in item:
            meta["context"] = item["context"]
        elif "passage" in item:
            meta["context"] = item["passage"]
        elif "article" in item:
            meta["context"] = item["article"]

        for key in ["subject", "level", "type", "supporting_facts", "num_choices", "choices"]:
            if key in item:
                meta[key] = item[key]

        return SampleRecord(
            sample_id=idx,
            source_id=source_id,
            question=question,
            answer_gt=answer_gt,
            dataset=dataset,
            language=language,
            answer_type=item.get("answer_type"),
            subcategory=item.get("subcategory"),
            meta=meta if meta else None,
        )