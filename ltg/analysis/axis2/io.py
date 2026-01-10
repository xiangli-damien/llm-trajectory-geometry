import json
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np


def save_axis2_results(
    out_dir: Path,
    span_eval: pd.DataFrame,
    span_delta: pd.DataFrame,
    span_quality: Dict[str, Any],
    length_eval: Dict[str, Any],
    config: Dict[str, Any],
    sample_scores: Optional[pd.DataFrame] = None,
    token_counts: Optional[pd.DataFrame] = None,
    consistency_check: Optional[Dict[str, Any]] = None,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    span_eval.to_parquet(out_dir / "axis2_span_eval.parquet", index=False)
    span_delta.to_parquet(out_dir / "axis2_span_delta.parquet", index=False)

    with open(out_dir / "axis2_span_quality.json", "w") as f:
        json.dump(span_quality, f, indent=2)

    with open(out_dir / "axis2_length_eval.json", "w") as f:
        json.dump(length_eval, f, indent=2)

    with open(out_dir / "axis2_config.json", "w") as f:
        json.dump(config, f, indent=2)

    if sample_scores is not None:
        sample_scores.to_parquet(out_dir / "axis2_sample_scores.parquet", index=False)

    if token_counts is not None:
        token_counts.to_parquet(out_dir / "axis2_token_counts.parquet", index=False)

    if consistency_check is not None:
        with open(out_dir / "axis2_consistency_check.json", "w") as f:
            json.dump(consistency_check, f, indent=2)


def load_axis2_results(out_dir: Path) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    results = {}

    span_eval_path = out_dir / "axis2_span_eval.parquet"
    if span_eval_path.exists():
        results["span_eval"] = pd.read_parquet(span_eval_path)

    span_delta_path = out_dir / "axis2_span_delta.parquet"
    if span_delta_path.exists():
        results["span_delta"] = pd.read_parquet(span_delta_path)

    span_quality_path = out_dir / "axis2_span_quality.json"
    if span_quality_path.exists():
        with open(span_quality_path, "r") as f:
            results["span_quality"] = json.load(f)

    length_eval_path = out_dir / "axis2_length_eval.json"
    if length_eval_path.exists():
        with open(length_eval_path, "r") as f:
            results["length_eval"] = json.load(f)

    config_path = out_dir / "axis2_config.json"
    if config_path.exists():
        with open(config_path, "r") as f:
            results["config"] = json.load(f)

    sample_scores_path = out_dir / "axis2_sample_scores.parquet"
    if sample_scores_path.exists():
        results["sample_scores"] = pd.read_parquet(sample_scores_path)

    token_counts_path = out_dir / "axis2_token_counts.parquet"
    if token_counts_path.exists():
        results["token_counts"] = pd.read_parquet(token_counts_path)

    consistency_path = out_dir / "axis2_consistency_check.json"
    if consistency_path.exists():
        with open(consistency_path, "r") as f:
            results["consistency_check"] = json.load(f)

    return results


def create_attribution_matrix(
    span_eval: pd.DataFrame,
    metric_col: str = "auroc",
) -> pd.DataFrame:
    pivot = span_eval.pivot(
        index="metric",
        columns="variant",
        values=metric_col,
    )
    return pivot


def create_delta_matrix(
    span_delta: pd.DataFrame,
    delta_col: str = "delta_auroc",
) -> pd.DataFrame:
    pivot = span_delta.pivot(
        index="metric",
        columns="variant",
        values=delta_col,
    )
    return pivot


def format_summary_table(
    span_eval: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    full_df = span_eval[span_eval["variant"] == "full"].copy()
    if len(full_df) == 0:
        return pd.DataFrame()

    full_df = full_df.sort_values("auroc", ascending=False).head(top_n)

    metrics = full_df["metric"].tolist()
    answer_df = span_eval[(span_eval["variant"] == "answer") & (span_eval["metric"].isin(metrics))]
    hall_df = span_eval[(span_eval["variant"] == "hall") & (span_eval["metric"].isin(metrics))]

    summary = full_df[["metric", "auroc", "direction"]].copy()
    summary = summary.rename(columns={"auroc": "full_auroc"})

    answer_map = dict(zip(answer_df["metric"], answer_df["auroc"]))
    hall_map = dict(zip(hall_df["metric"], hall_df["auroc"]))

    summary["answer_auroc"] = summary["metric"].map(answer_map)
    summary["hall_auroc"] = summary["metric"].map(hall_map)

    return summary