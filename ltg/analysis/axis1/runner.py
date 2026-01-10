from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..types import FilterSpec, MetricDirection, LayerSpec
from ..io.run_store import RunStore
from ..states.layer_select import apply_layer_selection
from ..metrics.axis1_cache import compute_cache
from ..metrics.axis1_metrics import scalar_metrics_from_cache
from ..metrics.evaluate import evaluate_metric
from ..metrics.axis1_stats import auroc_signed_best, compute_effect_size
from .io import save_axis1_results


@dataclass
class Axis1RunSpec:
    run_dir: str
    model: str
    dataset: str
    language: str = "en"
    
    label_col: str = "is_correct"
    positive_is: int = 1
    
    data_source: str = "mean"
    layer_spec: Optional[LayerSpec] = None
    
    out_root: Optional[str] = None
    
    eps: float = 1e-12
    disp_min: float = 1e-6
    ang_min: float = 1e-3
    
    save_sample_scores: bool = True
    compute_baselines: bool = True
    verbose: bool = True


def run_axis1(spec: Axis1RunSpec) -> Path:
    filter_spec = FilterSpec(
        require_in_zarr=True,
        verbose=spec.verbose,
    )
    
    store = RunStore.open(
        run_dir=spec.run_dir,
        model=spec.model,
        dataset=spec.dataset,
        language=spec.language,
        filter_spec=filter_spec,
        label_col=spec.label_col,
    )
    
    if spec.verbose:
        print(f"Loaded {store.info.n_samples} samples")
        print(f"  Correct: {store.info.n_correct}, Incorrect: {store.info.n_incorrect}")
        print(f"  Layers: {store.info.n_layers}, Hidden dim: {store.info.hidden_dim}")
    
    if spec.data_source == "mean":
        states = store.load_mean_states()
    elif spec.data_source == "prompt_last":
        states = store.load_prompt_last_states()
    else:
        raise ValueError(f"Unknown data_source: {spec.data_source}")
    
    if spec.layer_spec is not None:
        states = apply_layer_selection(states, spec.layer_spec)
    
    C = compute_cache(states, eps=spec.eps)
    scalar_scores, scalar_dirs = scalar_metrics_from_cache(
        C,
        eps=spec.eps,
        disp_min=spec.disp_min,
        ang_min=spec.ang_min,
    )
    
    eval_rows = []
    sample_scores_dict = {
        "sample_index": store.analysis_df["sample_index"].values,
        "label": store.labels,
    }
    
    for metric_name, scores in scalar_scores.items():
        direction = scalar_dirs[metric_name]
        
        valid = np.isfinite(scores)
        if np.sum(valid) < 10:
            continue
        
        ev = evaluate_metric(store.labels[valid], scores[valid], direction)
        au_signed, au_best = auroc_signed_best(store.labels, scores, direction)
        
        effect_sizes = compute_effect_size(scores, store.labels, metric_name)
        
        eval_rows.append({
            "metric": metric_name,
            "direction": direction.value,
            "auroc": ev["auroc"],
            "auroc_signed": au_signed,
            "auroc_best": au_best,
            "aupr": ev["aupr"],
            "fpr95": ev["fpr95"],
            "n_valid": int(np.sum(valid)),
            "cohen_d": effect_sizes["cohen_d"],
            "mann_whitney_u": effect_sizes["mann_whitney_u"],
            "cliff_delta": effect_sizes["cliff_delta"],
        })
        
        if spec.save_sample_scores:
            sample_scores_dict[metric_name] = scores
    
    eval_df = pd.DataFrame(eval_rows)
    
    baseline_df = None
    if spec.compute_baselines and len(store.analysis_df) > 0:
        baseline_rows = []
        baseline_cols = ["response_len", "entropy", "ppl", "max_prob", "prompt_len"]
        
        for col in baseline_cols:
            if col not in store.analysis_df.columns:
                continue
            
            values = store.analysis_df[col].values
            valid = np.isfinite(values)
            if np.sum(valid) < 10:
                continue
            
            if col in ["entropy", "ppl"]:
                direction = MetricDirection.LOWER_BETTER
            else:
                direction = MetricDirection.HIGHER_BETTER
            
            ev = evaluate_metric(store.labels[valid], values[valid], direction)
            au_signed, au_best = auroc_signed_best(store.labels, values, direction)
            
            baseline_rows.append({
                "metric": col,
                "direction": direction.value,
                "auroc": ev["auroc"],
                "auroc_signed": au_signed,
                "auroc_best": au_best,
                "aupr": ev["aupr"],
                "fpr95": ev["fpr95"],
                "n_valid": int(np.sum(valid)),
            })
            
            if spec.save_sample_scores:
                sample_scores_dict[f"baseline_{col}"] = values
        
        baseline_df = pd.DataFrame(baseline_rows)
    
    if spec.out_root is None:
        out_dir = Path(spec.run_dir) / "analysis" / "axis1" / spec.model / spec.dataset / spec.language / spec.label_col
    else:
        out_dir = Path(spec.out_root) / spec.model / spec.dataset / spec.language / spec.label_col
    
    out_dir.mkdir(parents=True, exist_ok=True)
    
    config = {
        "run_dir": spec.run_dir,
        "model": spec.model,
        "dataset": spec.dataset,
        "language": spec.language,
        "label_col": spec.label_col,
        "data_source": spec.data_source,
        "layer_spec": spec.layer_spec.__dict__ if spec.layer_spec else None,
        "n_samples": store.info.n_samples,
        "n_correct": store.info.n_correct,
        "n_incorrect": store.info.n_incorrect,
        "timestamp": datetime.now().isoformat(),
    }
    
    sample_scores = None
    if spec.save_sample_scores:
        sample_scores = pd.DataFrame(sample_scores_dict)
    
    save_axis1_results(
        out_dir=out_dir,
        eval_df=eval_df,
        baseline_df=baseline_df,
        config=config,
        sample_scores=sample_scores,
    )
    
    if spec.verbose:
        print(f"Results saved to {out_dir}")
        if eval_df is not None and len(eval_df) > 0:
            print(f"  Top metrics by AUROC:")
            top_metrics = eval_df.nlargest(5, "auroc_best")
            for _, row in top_metrics.iterrows():
                print(f"    {row['metric']:20s}: {row['auroc_best']:.4f}")
    
    return out_dir