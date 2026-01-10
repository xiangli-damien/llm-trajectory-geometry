#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import zarr
from tqdm import tqdm
from transformers import AutoTokenizer

from ..judge import JudgeClient, SpanMapper
from ..storage import ParquetManager


class JudgeProcessor:
    def __init__(self, args):
        self.args = args
        self.run_dir = Path(args.run_dir)
        if not self.run_dir.exists():
            raise ValueError(f"Run directory not found: {self.run_dir}")

        cache_path = self.run_dir / "judge_cache.sqlite"
        self.judge_client = JudgeClient(
            cache_path=cache_path,
            judge_model=args.judge_model,
            prompt_version=args.prompt_version,
        )

    def process_all(self):
        print("\n" + "=" * 80)
        print(f"{'JUDGE PROCESSING':^80}")
        print("=" * 80)
        print(f"Run directory: {self.run_dir}")
        print(f"Judge model: {self.args.judge_model}")
        print(f"Prompt version: {self.args.prompt_version}")

        filters = []
        if self.args.model:
            filters.append(("model", "==", self.args.model))
        if self.args.dataset:
            filters.append(("dataset", "==", self.args.dataset))
        if self.args.language:
            filters.append(("language", "==", self.args.language))

        print(f"Filters: {filters if filters else 'None'}")
        print("=" * 80 + "\n")

        records_path = self.run_dir / "parquet" / "records"
        if not records_path.exists():
            raise ValueError(f"No records directory found at {records_path}")

        dset = ds.dataset(records_path, format="parquet")
        for col, op, val in filters:
            if op == "==":
                dset = dset.filter(ds.field(col) == val)

        dset = dset.filter(ds.field("status") == 1)

        table = dset.to_table()
        df = table.to_pandas()
        print(f"Found {len(df)} samples to judge")

        if self.args.skip_judged:
            judge_root = self.run_dir / "parquet" / "judge"
            if judge_root.exists():
                try:
                    judge_ds = ds.dataset(judge_root, format="parquet")
                    judge_df = judge_ds.to_table().to_pandas()
                    judged_keys = set(zip(judge_df["run_id"], judge_df["model"], judge_df["dataset"], judge_df["language"], judge_df["sample_index"]))

                    df["key"] = list(zip(df["run_id"], df["model"], df["dataset"], df["language"], df["sample_index"]))
                    before = len(df)
                    df = df[~df["key"].isin(judged_keys)].drop(columns=["key"])
                    print(f"Skipping {before - len(df)} already judged samples")
                except Exception:
                    pass

        if len(df) == 0:
            print("No samples to process")
            return

        grouped = df.groupby(["model", "dataset", "language"])
        for (model, dataset_name, language), group_df in grouped:
            print(f"\nProcessing {model} / {dataset_name} / {language}: {len(group_df)} samples")
            self._process_group(group_df, model, dataset_name, language)

    def _process_group(self, df, model_name: str, dataset_name: str, language: str):
        import zarr  # Fix: ensure zarr is in local scope
        model_path = Path(self.args.model_root) / model_name
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)

        zarr_path = self.run_dir / "zarr" / f"{model_name}__{dataset_name}__{language}.zarr"

        grp = None
        if zarr_path.exists():
            store_kind = "dir"
            meta_path = zarr_path / "storage_meta.json"
            if meta_path.exists():
                with open(meta_path) as f:
                    store_kind = json.load(f).get("store_kind", "dir")

            if store_kind == "lmdb":
                try:
                    import zarr; import zarr.storage
                    store = zarr.storage.LMDBStore(str(zarr_path / "arrays.lmdb"), readonly=True)
                except Exception:
                    store = zarr.DirectoryStore(str(zarr_path))
            else:
                store = zarr.DirectoryStore(str(zarr_path))

            grp = zarr.open_group(store=store, mode="r")

        judge_dir = (
            self.run_dir
            / "parquet"
            / "judge"
            / f"judge_model={self.args.judge_model}"
            / f"prompt_v={self.args.prompt_version}"
            / f"model={model_name}"
            / f"dataset={dataset_name}"
            / f"language={language}"
        )
        pm = ParquetManager(judge_dir, schema_name="judge")

        batch = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Judging"):
            sample_index = int(row["sample_index"])

            context = None
            if "meta" in row and pd.notna(row["meta"]) and row["meta"]:
                try:
                    meta = json.loads(row["meta"]) if isinstance(row["meta"], str) else row["meta"]
                    if isinstance(meta, dict):
                        context = meta.get("context")
                except Exception:
                    context = None

            jr = self.judge_client.judge(
                dataset=dataset_name,
                question=row["question"],
                answer_gt=row["answer_gt"],
                response_text=row["response_text_raw"],
                context=context,
            )

            token_ids = None
            if grp and "answer_tok_ptr" in grp and "answer_tok_ids" in grp:
                try:
                    ptr = grp["answer_tok_ptr"]
                    vals = grp["answer_tok_ids"]
                    start = int(ptr[sample_index])
                    end = int(ptr[sample_index + 1])
                    token_ids = vals[start:end].tolist()
                except Exception:
                    token_ids = None

            if token_ids and jr.answer_quote:
                span = SpanMapper.map_quote_to_token_span(tokenizer, token_ids, row["response_text_raw"], jr.answer_quote)
                if span:
                    jr.answer_span_tok = list(span)

            if token_ids and jr.hallucination_quotes:
                spans = []
                for h in jr.hallucination_quotes:
                    sp = SpanMapper.map_quote_to_token_span(tokenizer, token_ids, row["response_text_raw"], h["quote"])
                    if sp:
                        spans.append(list(sp))
                if spans:
                    jr.hallucination_spans_tok = spans

            batch.append(
                {
                    "run_id": row["run_id"],
                    "model": model_name,
                    "dataset": dataset_name,
                    "language": language,
                    "sample_index": sample_index,
                    "source_id": row["source_id"],
                    "is_correct": bool(jr.is_correct),
                    "has_hallucination": bool(jr.has_hallucination),
                    "final_answer": jr.final_answer,
                    "answer_quote": jr.answer_quote,
                    "answer_span_tok": jr.answer_span_tok,
                    "hallucination_quotes": [h["quote"] for h in jr.hallucination_quotes],
                    "hallucination_spans_tok": jr.hallucination_spans_tok,
                    "judge_confidence": float(jr.judge_confidence),
                    "judge_model": jr.judge_model,
                    "prompt_version": jr.prompt_version,
                    "prompt_tokens": jr.prompt_tokens,
                    "completion_tokens": jr.completion_tokens,
                    "total_tokens": jr.total_tokens,
                    "error_msg": None,
                }
            )

            if len(batch) >= 100:
                pm.save_records(batch, flush=True)
                batch.clear()

        if batch:
            pm.save_records(batch, flush=True)
        pm.close()


def main():
    parser = argparse.ArgumentParser(description="Judge collected samples using LLM")

    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--model-root", type=str, default="storage/models")

    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--language", type=str, default=None)

    parser.add_argument("--judge-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--prompt-version", type=str, default="v1")

    parser.add_argument("--skip-judged", action="store_true")

    args = parser.parse_args()
    JudgeProcessor(args).process_all()


if __name__ == "__main__":
    main()