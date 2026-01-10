import json
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd


def save_axis1_results(
    out_dir: Path,
    eval_df: pd.DataFrame,
    baseline_df: Optional[pd.DataFrame],
    config: Dict[str, Any],
    sample_scores: Optional[pd.DataFrame] = None,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    eval_df.to_parquet(out_dir / "axis1_eval.parquet", index=False)
    
    if baseline_df is not None:
        baseline_df.to_parquet(out_dir / "axis1_baselines.parquet", index=False)
    
    with open(out_dir / "axis1_config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    if sample_scores is not None:
        sample_scores.to_parquet(out_dir / "axis1_sample_scores.parquet", index=False)


def load_axis1_results(out_dir: Path) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    results = {}
    
    eval_path = out_dir / "axis1_eval.parquet"
    if eval_path.exists():
        results["eval_df"] = pd.read_parquet(eval_path)
    
    baseline_path = out_dir / "axis1_baselines.parquet"
    if baseline_path.exists():
        results["baseline_df"] = pd.read_parquet(baseline_path)
    
    config_path = out_dir / "axis1_config.json"
    if config_path.exists():
        with open(config_path, "r") as f:
            results["config"] = json.load(f)
    
    sample_scores_path = out_dir / "axis1_sample_scores.parquet"
    if sample_scores_path.exists():
        results["sample_scores"] = pd.read_parquet(sample_scores_path)
    
    return results