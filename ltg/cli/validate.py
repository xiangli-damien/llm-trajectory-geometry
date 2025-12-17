#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import zarr
from transformers import AutoTokenizer
from tqdm import tqdm


class DataValidator:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        if not self.run_dir.exists():
            raise ValueError(f"Run directory not found: {self.run_dir}")
        
        self.validation_results: Dict[str, List[str]] = {
            "errors": [],
            "warnings": [],
            "info": []
        }

    def validate_all(self) -> bool:
        print("\n" + "=" * 80)
        print(f"{'DATA VALIDATION':^80}")
        print("=" * 80)
        print(f"Run directory: {self.run_dir}")
        print("=" * 80 + "\n")

        records_path = self.run_dir / "parquet" / "records"
        if not records_path.exists():
            self.validation_results["errors"].append(f"Records directory not found: {records_path}")
            return False

        dset = ds.dataset(records_path, format="parquet")
        table = dset.to_table()
        df = table.to_pandas()
        
        print(f"Found {len(df)} total records")

        grouped = df.groupby(["model", "dataset", "language"])
        
        for (model_name, dataset_name, language), group_df in grouped:
            print(f"\nValidating {model_name} / {dataset_name} / {language}: {len(group_df)} samples")
            self._validate_group(group_df, model_name, dataset_name, language)

        self._print_results()
        return len(self.validation_results["errors"]) == 0

    def _validate_group(self, df: pd.DataFrame, model_name: str, dataset_name: str, language: str):
        zarr_path = self.run_dir / "zarr" / f"{model_name}__{dataset_name}__{language}.zarr"
        
        if not zarr_path.exists():
            self.validation_results["warnings"].append(
                f"Zarr storage not found for {model_name}/{dataset_name}/{language}"
            )
            return

        store_kind = "dir"
        meta_path = zarr_path / "storage_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                store_kind = json.load(f).get("store_kind", "dir")

        if store_kind == "lmdb":
            try:
                import zarr.storage as zarr_storage
                store = zarr_storage.LMDBStore(str(zarr_path / "arrays.lmdb"), readonly=True)
            except Exception:
                store = zarr.DirectoryStore(str(zarr_path))
        else:
            store = zarr.DirectoryStore(str(zarr_path))

        grp = zarr.open_group(store=store, mode="r")

        print("  Checking pointer monotonicity...")
        self._check_pointer_monotonicity(grp, len(df))

        print("  Checking token alignment...")
        model_path = Path("storage/models") / model_name
        if model_path.exists():
            tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
            self._check_token_alignment(df, grp, tokenizer)
        else:
            self.validation_results["warnings"].append(f"Model not found for token validation: {model_path}")

        print("  Checking hidden state consistency...")
        self._check_hidden_state_consistency(grp)

    def _check_pointer_monotonicity(self, grp: zarr.Group, n_samples: int):
        if "answer_tok_ptr" not in grp:
            self.validation_results["errors"].append("Missing answer_tok_ptr array")
            return

        ptr = grp["answer_tok_ptr"]
        ptr_vals = np.asarray(ptr[:min(n_samples + 1, ptr.shape[0])])

        for i in range(len(ptr_vals) - 1):
            if ptr_vals[i] > ptr_vals[i + 1]:
                self.validation_results["errors"].append(
                    f"Non-monotonic pointers at index {i}: {ptr_vals[i]} > {ptr_vals[i+1]}"
                )
                
            if ptr_vals[i] < 0:
                self.validation_results["errors"].append(
                    f"Negative pointer at index {i}: {ptr_vals[i]}"
                )

        final_ptr = int(ptr_vals[-1])
        if "answer_tok_ids" in grp:
            tok_len = int(grp["answer_tok_ids"].shape[0])
            if final_ptr != tok_len:
                self.validation_results["errors"].append(
                    f"Final pointer {final_ptr} != token array length {tok_len}"
                )
        
        self.validation_results["info"].append(f"Pointer range: 0 to {final_ptr}")

    def _check_token_alignment(self, df: pd.DataFrame, grp: zarr.Group, tokenizer):
        if "answer_tok_ids" not in grp or "answer_tok_ptr" not in grp:
            self.validation_results["warnings"].append("Missing token arrays for alignment check")
            return

        tok_ids = grp["answer_tok_ids"]
        tok_ptr = grp["answer_tok_ptr"]

        n_check = min(10, len(df))
        ok_df = df[df["status"] == 1]
        
        if len(ok_df) == 0:
            self.validation_results["warnings"].append("No OK samples to check token alignment")
            return

        sample_df = ok_df.sample(n=min(n_check, len(ok_df)), random_state=42)

        misaligned = 0
        for _, row in sample_df.iterrows():
            idx = int(row["sample_index"])
            start = int(tok_ptr[idx])
            end = int(tok_ptr[idx + 1])
            
            if end > start:
                ids = tok_ids[start:end].tolist()
                decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                
                if row["response_text_raw"] and decoded != row["response_text_raw"]:
                    misaligned += 1

        if misaligned > 0:
            self.validation_results["errors"].append(
                f"Token decode mismatch in {misaligned}/{len(sample_df)} checked samples"
            )
        else:
            self.validation_results["info"].append(f"Token alignment verified on {len(sample_df)} samples")

    def _check_hidden_state_consistency(self, grp: zarr.Group):
        if "answer_tok_values" in grp and "answer_tok_ids" in grp:
            hs_len = int(grp["answer_tok_values"].shape[0])
            tok_len = int(grp["answer_tok_ids"].shape[0])
            
            if hs_len != tok_len:
                self.validation_results["errors"].append(
                    f"Hidden state length {hs_len} != token length {tok_len}"
                )
            else:
                self.validation_results["info"].append(f"Hidden states aligned with {tok_len} tokens")

        layer_indices = grp.attrs.get("layer_indices", [])
        if layer_indices:
            self.validation_results["info"].append(f"Stored layers: {layer_indices}")

    def _print_results(self):
        print("\n" + "-" * 60)
        print("VALIDATION RESULTS")
        print("-" * 60)

        if self.validation_results["errors"]:
            print("\nERRORS:")
            for err in self.validation_results["errors"]:
                print(f"  ❌ {err}")

        if self.validation_results["warnings"]:
            print("\nWARNINGS:")
            for warn in self.validation_results["warnings"]:
                print(f"  ⚠️  {warn}")

        if self.validation_results["info"]:
            print("\nINFO:")
            for info in self.validation_results["info"]:
                print(f"  ✓ {info}")

        print("-" * 60)
        
        if not self.validation_results["errors"]:
            print("✅ Validation PASSED")
        else:
            print("❌ Validation FAILED")


def main():
    parser = argparse.ArgumentParser(description="Validate collected data integrity")
    parser.add_argument("--run-dir", type=str, required=True, help="Run directory to validate")
    
    args = parser.parse_args()
    
    validator = DataValidator(Path(args.run_dir))
    success = validator.validate_all()
    
    exit(0 if success else 1)


if __name__ == "__main__":
    main()