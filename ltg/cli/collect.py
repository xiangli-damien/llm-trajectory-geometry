#!/usr/bin/env python3
import argparse
import gc
import json
import signal
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, List

import torch
from tqdm import tqdm

from ..core import DataProcessor, ModelManager
from ..data import DatasetRegistry, PromptTemplateManager
from ..storage import ParquetManager, ZarrManager
from ..utils.seed import set_seed
from ..utils.types import GenerationConfig, HiddenStateSpec, SampleStatus


@contextmanager
def time_limit(seconds: int):
    def handler(signum, frame):
        raise TimeoutError("Sample processing timeout")

    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


class DataCollector:
    AVAILABLE_MODELS = ["Llama-3-8B-Instruct", "Mistral-7B-Instruct-v0.2", "Qwen2-7B-Instruct"]
    AVAILABLE_DATASETS = ["mmlu", "gsm8k", "mgsm", "math", "commonsenseqa", "hotpotqa", "theoremqa", "belebele"]

    def __init__(self, args):
        self.args = args
        self.data_root = Path(args.data_root)
        self.model_root = Path(args.model_root)
        self.output_root = self._setup_output_dir()

        self.gen_config = GenerationConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            do_sample=False,
        )

        self.hidden_state_spec = HiddenStateSpec(
            need_per_token=args.save_per_token,
            need_mean=True,
            need_prompt_last=True,
            layers=self._parse_layers(args.layers),
            layer_mode=args.layer_mode,
        )

        self.results: Dict[str, Any] = {
            "run_id": self.output_root.name,
            "start_time": datetime.now().isoformat(),
            "configuration": vars(args),
            "models": {},
        }

    def _parse_layers(self, layers_str: Optional[str]) -> Optional[List[int]]:
        if not layers_str:
            return None
        try:
            return [int(x.strip()) for x in layers_str.split(",")]
        except Exception:
            return None

    def _setup_output_dir(self) -> Path:
        out = Path(self.args.output_dir)
        out.mkdir(parents=True, exist_ok=True)

        if self.args.resume and self.args.run_id:
            run_dir = out / self.args.run_id
            if not run_dir.exists():
                raise ValueError(f"Resume directory {run_dir} not found")
            print(f"Resuming run: {self.args.run_id}")
            return run_dir

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"run_{timestamp}_m{len(self.args.models)}_d{len(self.args.datasets)}"
        run_dir = out / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        with open(run_dir / "run_config.json", "w") as f:
            json.dump({"run_id": run_id, "timestamp": timestamp, "args": vars(self.args)}, f, indent=2)

        return run_dir

    def collect_all(self):
        total_start = time.time()

        print("\n" + "=" * 80)
        print(f"{'DATA COLLECTION CONFIGURATION':^80}")
        print("=" * 80)
        print(f"Output: {self.output_root}")
        print(f"Models: {', '.join(self.args.models)}")
        print(f"Datasets: {', '.join(self.args.datasets)}")
        print(f"Language: {self.args.language}")
        print(f"Max samples: {self.args.max_samples or 'All'}")
        print(f"Max tokens: {self.args.max_new_tokens}")
        print(f"Zarr store: {self.args.zarr_store}")
        print(f"Save per-token: {self.args.save_per_token}")
        print(f"Layer mode: {self.args.layer_mode}")
        if self.args.layers:
            print(f"Layers: {self.args.layers}")
        print("=" * 80 + "\n")

        sample_indices = self._get_sample_indices()
        if sample_indices is not None:
            print(f"Processing {len(sample_indices)} specific samples from indices file")

        for model_name in self.args.models:
            self.results["models"][model_name] = self._collect_model(model_name, sample_indices)

        total_time = time.time() - total_start
        self.results["end_time"] = datetime.now().isoformat()
        self.results["total_time_seconds"] = total_time

        with open(self.output_root / "collection_results.json", "w") as f:
            json.dump(self.results, f, indent=2)

        self._print_summary(total_time)

    def _get_sample_indices(self) -> Optional[List[int]]:
        if self.args.indices_file:
            with open(self.args.indices_file, "r") as f:
                return [int(line.strip()) for line in f if line.strip().isdigit()]
        
        if self.args.start_index is not None and self.args.end_index is not None:
            return list(range(self.args.start_index, self.args.end_index))
        
        return None

    def _collect_model(self, model_name: str, sample_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        print(f"\n{'=' * 60}\nProcessing Model: {model_name}\n{'=' * 60}\n")
        self._clear_gpu_memory()

        mm = ModelManager(model_name=model_name, model_path=str(self.model_root / model_name))
        mm.load_model()
        mm.set_output_scores(False)

        print(f"✓ Model loaded: {mm.metadata.n_layers} layers, {mm.metadata.hidden_dim} dim")

        model_results: Dict[str, Any] = {"model_name": model_name, "start_time": datetime.now().isoformat(), "datasets": {}}

        for ds_name in self.args.datasets:
            model_results["datasets"][ds_name] = self._collect_dataset(mm, ds_name, sample_indices)

        del mm
        self._clear_gpu_memory()

        model_results["end_time"] = datetime.now().isoformat()
        return model_results

    def _collect_dataset(self, model_manager: ModelManager, dataset_name: str, sample_indices: Optional[List[int]] = None) -> Dict[str, Any]:
        print(f"\nProcessing {dataset_name}...")

        ptm = PromptTemplateManager()
        dr = DatasetRegistry(self.data_root)
        samples = dr.load_samples(dataset_name=dataset_name, language=self.args.language, max_samples=self.args.max_samples)
        n_samples = len(samples)

        dp = DataProcessor(
            model_manager=model_manager,
            prompt_template_manager=ptm,
            hidden_state_spec=self.hidden_state_spec,
            dataset_name=dataset_name,
        )

        zarr_path = self.output_root / "zarr" / f"{model_manager.model_name}__{dataset_name}__{self.args.language}.zarr"
        zarr_manager = ZarrManager(
            storage_path=zarr_path,
            model_metadata=model_manager.metadata,
            hidden_state_spec=self.hidden_state_spec,
            n_samples_estimate=n_samples,
            chunk_t=self.args.zarr_chunk_t,
            store_kind=self.args.zarr_store,
        )

        parquet_dir = (
            self.output_root
            / "parquet"
            / "records"
            / f"model={model_manager.model_name}"
            / f"dataset={dataset_name}"
            / f"language={self.args.language}"
        )
        parquet_manager = ParquetManager(parquet_dir, schema_name="records")

        start_idx = 0
        if self.args.resume:
            start_idx = zarr_manager.get_resume_index()
            if start_idx > 0:
                print(f"Resuming {dataset_name} at sample index {start_idx}")

        records = []
        correct_count = 0
        error_count = 0
        processed_count = 0
        skipped_count = 0

        try:
            with tqdm(total=n_samples, desc=f"{dataset_name:15}", unit="sample", initial=start_idx) as pbar:
                for i, sample in enumerate(samples):
                    if i < start_idx:
                        continue

                    if sample_indices is not None and i not in sample_indices:
                        skipped_count += 1
                        ptr_start, ptr_end = zarr_manager.mark_empty(i, SampleStatus.SKIPPED)
                        records.append(
                            {
                                "run_id": self.output_root.name,
                                "model": model_manager.model_name,
                                "dataset": dataset_name,
                                "language": self.args.language,
                                "sample_index": i,
                                "source_id": sample.source_id,
                                "question": sample.question,
                                "prompt_text": None,
                                "response_text_raw": None,
                                "response_text_display": None,
                                "answer_gt": sample.answer_gt,
                                "answer_type": sample.answer_type,
                                "ptr_start": ptr_start,
                                "ptr_end": ptr_end,
                                "prompt_len": None,
                                "response_len": None,
                                "max_prob": None,
                                "ppl": None,
                                "entropy": None,
                                "finish_reason": None,
                                "status": int(SampleStatus.SKIPPED),
                                "parser_extracted_answer": None,
                                "parser_is_correct": None,
                                "meta": sample.meta,
                                "error_msg": "Skipped by indices filter",
                            }
                        )
                        pbar.update(1)
                        continue

                    context = sample.meta.get("context") if sample.meta else None
                    prompt = ptm.get_prompt(
                        dataset=sample.dataset,
                        question=sample.question,
                        answer_type=sample.answer_type,
                        language=sample.language,
                        context=context,
                    )

                    try:
                        with time_limit(self.args.timeout_s):
                            processed = dp.process_sample(sample, self.gen_config)

                        processed_count += 1
                        if processed.parser_is_correct:
                            correct_count += 1

                        ptr_start, ptr_end = zarr_manager.save_sample(
                            sample_idx=i,
                            hidden_state_data=processed.hidden_state_data,
                            token_ids=processed.response_token_ids,
                            status=SampleStatus.OK,
                        )

                        record = {
                            "run_id": self.output_root.name,
                            "model": model_manager.model_name,
                            "dataset": dataset_name,
                            "language": self.args.language,
                            "sample_index": i,
                            "source_id": processed.source_id,
                            "question": processed.question,
                            "prompt_text": processed.prompt_text,
                            "response_text_raw": processed.response_text_raw,
                            "response_text_display": processed.response_text_display,
                            "answer_gt": processed.answer_gt,
                            "answer_type": processed.answer_type,
                            "ptr_start": ptr_start,
                            "ptr_end": ptr_end,
                            "prompt_len": processed.prompt_length,
                            "response_len": processed.response_length,
                            "max_prob": processed.generation_metrics.max_probability,
                            "ppl": processed.generation_metrics.perplexity,
                            "entropy": processed.generation_metrics.entropy,
                            "finish_reason": processed.finish_reason,
                            "status": int(processed.status),
                            "parser_extracted_answer": processed.parser_extracted_answer,
                            "parser_is_correct": processed.parser_is_correct,
                            "meta": processed.meta,
                            "error_msg": None,
                        }
                        records.append(record)

                        processed.hidden_state_data.per_token_states = None
                        processed.hidden_state_data.mean_states = None
                        processed.hidden_state_data.prompt_final_state = None

                        acc = (correct_count / processed_count * 100) if processed_count else 0.0
                        pbar.set_postfix({"Acc": f"{acc:.1f}%", "Err": error_count, "Skip": skipped_count})

                        if len(records) >= self.args.flush_every:
                            parquet_manager.save_records(records, flush=True)
                            records.clear()

                    except TimeoutError:
                        error_count += 1
                        ptr_start, ptr_end = zarr_manager.mark_empty(i, SampleStatus.TIMEOUT)
                        records.append(
                            {
                                "run_id": self.output_root.name,
                                "model": model_manager.model_name,
                                "dataset": dataset_name,
                                "language": self.args.language,
                                "sample_index": i,
                                "source_id": sample.source_id,
                                "question": sample.question,
                                "prompt_text": prompt,
                                "response_text_raw": None,
                                "response_text_display": None,
                                "answer_gt": sample.answer_gt,
                                "answer_type": sample.answer_type,
                                "ptr_start": ptr_start,
                                "ptr_end": ptr_end,
                                "prompt_len": None,
                                "response_len": None,
                                "max_prob": None,
                                "ppl": None,
                                "entropy": None,
                                "finish_reason": None,
                                "status": int(SampleStatus.TIMEOUT),
                                "parser_extracted_answer": None,
                                "parser_is_correct": None,
                                "meta": sample.meta,
                                "error_msg": "Timeout",
                            }
                        )
                    except Exception as e:
                        error_count += 1
                        ptr_start, ptr_end = zarr_manager.mark_empty(i, SampleStatus.ERROR)
                        records.append(
                            {
                                "run_id": self.output_root.name,
                                "model": model_manager.model_name,
                                "dataset": dataset_name,
                                "language": self.args.language,
                                "sample_index": i,
                                "source_id": sample.source_id,
                                "question": sample.question,
                                "prompt_text": prompt,
                                "response_text_raw": None,
                                "response_text_display": None,
                                "answer_gt": sample.answer_gt,
                                "answer_type": sample.answer_type,
                                "ptr_start": ptr_start,
                                "ptr_end": ptr_end,
                                "prompt_len": None,
                                "response_len": None,
                                "max_prob": None,
                                "ppl": None,
                                "entropy": None,
                                "finish_reason": None,
                                "status": int(SampleStatus.ERROR),
                                "parser_extracted_answer": None,
                                "parser_is_correct": None,
                                "meta": sample.meta,
                                "error_msg": str(e)[:500],
                            }
                        )

                    pbar.update(1)

                    if (i + 1) % 50 == 0:
                        torch.cuda.empty_cache()
                        gc.collect()

        finally:
            if records:
                parquet_manager.save_records(records, flush=True)
            parquet_manager.close()
            zarr_manager.finalize()

            zarr_path.mkdir(parents=True, exist_ok=True)
            with open(zarr_path / "storage_meta.json", "w") as f:
                json.dump(
                    {
                        "store_kind": self.args.zarr_store,
                        "hidden_state_spec": {
                            "need_per_token": self.hidden_state_spec.need_per_token,
                            "need_mean": self.hidden_state_spec.need_mean,
                            "need_prompt_last": self.hidden_state_spec.need_prompt_last,
                            "layers": self.hidden_state_spec.layers,
                            "layer_mode": self.hidden_state_spec.layer_mode,
                        },
                        "n_samples": n_samples,
                        "n_processed": processed_count,
                        "n_skipped": skipped_count,
                    },
                    f,
                    indent=2,
                )

        accuracy = correct_count / processed_count if processed_count else 0.0
        print(f"✓ {dataset_name}: {correct_count}/{processed_count} correct ({accuracy:.1%}), {error_count} errors, {skipped_count} skipped")

        return {
            "n_samples": n_samples,
            "n_processed": processed_count,
            "n_correct": correct_count,
            "n_errors": error_count,
            "n_skipped": skipped_count,
            "accuracy": accuracy,
        }

    def _clear_gpu_memory(self):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    def _print_summary(self, total_time: float):
        print("\n" + "=" * 80)
        print(f"{'COLLECTION COMPLETE':^80}")
        print("=" * 80)

        total_correct = 0
        total_processed = 0

        for model_name, model_data in self.results["models"].items():
            print(f"\n{model_name}:")
            for ds_name, stats in model_data.get("datasets", {}).items():
                n_processed = stats.get("n_processed", 0)
                n_correct = stats.get("n_correct", 0)
                acc = stats.get("accuracy", 0)
                print(f"  {ds_name:15}: {n_correct:4}/{n_processed:4} ({acc:.1%})")
                total_processed += n_processed
                total_correct += n_correct

        overall_acc = total_correct / total_processed if total_processed else 0.0
        print(f"\nTotal: {total_correct}/{total_processed} ({overall_acc:.1%})")
        print(f"Time: {total_time/60:.1f} minutes")
        print(f"Output: {self.output_root}")
        print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Collect hidden states from LLM inference")

    parser.add_argument("--data-root", type=str, default="storage/datasets")
    parser.add_argument("--model-root", type=str, default="storage/models")
    parser.add_argument("--output-dir", type=str, default="storage/runs")

    parser.add_argument("--models", nargs="+", default=["Qwen2-7B-Instruct"], choices=DataCollector.AVAILABLE_MODELS)
    parser.add_argument("--datasets", nargs="+", default=DataCollector.AVAILABLE_DATASETS, choices=DataCollector.AVAILABLE_DATASETS)

    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=1024)

    parser.add_argument("--save-per-token", action="store_true", default=False)
    parser.add_argument("--layer-mode", choices=["all", "last", "subset"], default="all")
    parser.add_argument("--layers", type=str, default=None, help="Comma-separated layer indices to extract")
    parser.add_argument("--zarr-store", choices=["dir", "lmdb"], default="dir")
    parser.add_argument("--zarr-chunk-t", type=int, default=128)

    parser.add_argument("--flush-every", type=int, default=100)
    parser.add_argument("--timeout-s", type=int, default=300)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-id", type=str, help="Resume specific run")

    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--indices-file", type=str, default=None, help="File with sample indices to process")

    args = parser.parse_args()
    set_seed(args.seed)

    collector = DataCollector(args)
    collector.collect_all()


if __name__ == "__main__":
    main()