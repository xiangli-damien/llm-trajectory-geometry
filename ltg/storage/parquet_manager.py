import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class ParquetManager:
    def __init__(self, output_dir: Path, schema_name: Literal["records", "judge"] = "records"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.schema_name = schema_name
        self._writer: Optional[pq.ParquetWriter] = None
        self._schema: pa.Schema = self._get_fixed_schema(schema_name)
        self._part_counter = 0
        self._scan_existing_parts()

    def _scan_existing_parts(self) -> None:
        existing = sorted(self.output_dir.glob("part-*.parquet"))
        if existing:
            last = existing[-1]
            last_number = int(last.stem.split("-")[1])
            self._part_counter = last_number + 1

    def _get_fixed_schema(self, name: str) -> pa.Schema:
        if name == "records":
            return pa.schema(
                [
                    ("run_id", pa.string()),
                    ("model", pa.string()),
                    ("dataset", pa.string()),
                    ("language", pa.string()),
                    ("sample_index", pa.int64()),
                    ("source_id", pa.string()),
                    ("question", pa.string()),
                    ("prompt_text", pa.string()),
                    ("response_text_raw", pa.string()),
                    ("response_text_display", pa.string()),
                    ("answer_gt", pa.string()),
                    ("answer_type", pa.string()),
                    ("ptr_start", pa.int64()),
                    ("ptr_end", pa.int64()),
                    ("prompt_len", pa.int64()),
                    ("response_len", pa.int64()),
                    ("max_prob", pa.float64()),
                    ("ppl", pa.float64()),
                    ("entropy", pa.float64()),
                    ("finish_reason", pa.string()),
                    ("status", pa.int32()),
                    ("parser_extracted_answer", pa.string()),
                    ("parser_is_correct", pa.bool_()),
                    ("meta", pa.string()),
                    ("error_msg", pa.string()),
                ]
            )

        if name == "judge":
            return pa.schema(
                [
                    ("run_id", pa.string()),
                    ("model", pa.string()),
                    ("dataset", pa.string()),
                    ("language", pa.string()),
                    ("sample_index", pa.int64()),
                    ("source_id", pa.string()),
                    ("is_correct", pa.bool_()),
                    ("has_hallucination", pa.bool_()),
                    ("final_answer", pa.string()),
                    ("answer_quote", pa.string()),
                    ("answer_span_tok", pa.string()),
                    ("hallucination_quotes", pa.string()),
                    ("hallucination_spans_tok", pa.string()),
                    ("judge_confidence", pa.float64()),
                    ("judge_model", pa.string()),
                    ("prompt_version", pa.string()),
                    ("prompt_tokens", pa.int64()),
                    ("completion_tokens", pa.int64()),
                    ("total_tokens", pa.int64()),
                    ("error_msg", pa.string()),
                ]
            )

        raise ValueError(f"Unknown schema_name={name}")

    def save_records(self, records: List[Dict[str, Any]], flush: bool = False) -> None:
        if not records:
            return

        normalized_rows: List[Dict[str, Any]] = []

        for r in records:
            row: Dict[str, Any] = {}

            if "meta" in r and isinstance(r["meta"], (dict, list)):
                r = dict(r)
                r["meta"] = json.dumps(r["meta"], ensure_ascii=False)

            for k in ["answer_span_tok", "hallucination_quotes", "hallucination_spans_tok"]:
                if k in r and isinstance(r[k], (dict, list)):
                    r = dict(r)
                    r[k] = json.dumps(r[k], ensure_ascii=False)

            for col in self._schema.names:
                row[col] = r.get(col, None)

            normalized_rows.append(row)

        df = pd.DataFrame(normalized_rows)
        df = df[self._schema.names]

        table = pa.Table.from_pandas(df, schema=self._schema, preserve_index=False)

        if self._writer is None:
            self._open_new_part()

        self._writer.write_table(table)

        if flush:
            self.flush()

    def _open_new_part(self) -> None:
        if self._writer:
            self._writer.close()
        part_file = self.output_dir / f"part-{self._part_counter:06d}.parquet"
        self._writer = pq.ParquetWriter(part_file, self._schema)
        self._part_counter += 1

    def flush(self) -> None:
        if self._writer:
            self._writer.close()
            self._writer = None

    def close(self) -> None:
        self.flush()