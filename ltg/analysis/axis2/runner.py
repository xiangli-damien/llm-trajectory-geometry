from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..types import FilterSpec, MetricDirection
from ..io.run_store import RunStore
from ..spans.types import SpanSet
from ..spans.parse import parse_span, parse_span_list
from ..spans.variants import (
    SpanVariantSpec,
    STANDARD_VARIANTS,
    build_variant_spanset,
    create_variant_specs,
)
from ..spans.quality import compute_span_quality
from ..states.token_store import TokenStore
from ..states.aggregate import (
    aggregate_states_for_variant,
    aggregate_full_mean,
    verify_full_mean_consistency,
    compute_variant_token_counts,
)
from ..metrics.axis1_cache import compute_cache
from ..metrics.axis1_metrics import scalar_metrics_from_cache
from ..metrics.evaluate import evaluate_metric
from ..metrics.axis1_stats import auroc_signed_best, compute_effect_size
from .io import save_axis2_results


@dataclass
class Axis2RunSpec:
    run_dir: str
    model: str
    dataset: str
    language: str = "en"

    label_col: str = "is_correct"
    positive_is: int = 1

    span_variants: Optional[List[str]] = None

    out_root: Optional[str] = None

    inclusive_end: bool = False
    answer_col: str = "answer_span_tok"
    hall_col: str = "hallucination_spans_tok"

    eps: float = 1e-12
    disp_min: float = 1e-6
    ang_min: float = 1e-3

    save_sample_scores: bool = True
    verify_consistency: bool = True
    consistency_tolerance: float = 1e-4

    verbose: bool = True


def run_axis2(spec: Axis2RunSpec) -> Path:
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

    if not store.has_token_stream():
        raise ValueError("Token stream not available in zarr - cannot compute span metrics")

    token_store = store.get_token_store()
    token_lengths = store.token_lengths
    row_indices = store.row_indices
    labels = store.labels
    analysis_df = store.analysis_df

    if spec.span_variants is None:
        variant_specs = STANDARD_VARIANTS
    else:
        variant_specs = create_variant_specs(spec.span_variants)

    span_quality = compute_span_quality(
        analysis_df,
        token_lengths,
        inclusive_end=spec.inclusive_end,
        answer_col=spec.answer_col,
        hall_col=spec.hall_col,
    )

    if spec.verbose:
        print(f"Span quality:")
        print(f"  Answer span coverage: {span_quality.n_has_answer_span}/{span_quality.n_samples}")
        print(f"  Hall span coverage: {span_quality.n_has_hall_span}/{span_quality.n_samples}")
        if span_quality.n_oob_answer_span > 0:
            print(f"  Warning: {span_quality.n_oob_answer_span} answer spans out of bounds")
        if span_quality.n_oob_hall_span > 0:
            print(f"  Warning: {span_quality.n_oob_hall_span} hall spans out of bounds")

    length_eval = {}
    length_eval["token_length"] = evaluate_metric(
        labels,
        token_lengths.astype(np.float32),
        MetricDirection.HIGHER_BETTER,
    )

    if spec.verbose:
        print(f"Token length AUROC: {length_eval['token_length']['auroc']:.4f}")

    consistency_check = None
    if spec.verify_consistency:
        if spec.verbose:
            print("Verifying full mean consistency...")

        stored_mean = store.load_mean_states()
        consistency_check = verify_full_mean_consistency(
            token_store,
            row_indices,
            stored_mean,
            tolerance=spec.consistency_tolerance,
        )

        if spec.verbose:
            print(f"  Max abs diff: {consistency_check['max_abs_diff']:.6f}")
            print(f"  Mean abs diff: {consistency_check['mean_abs_diff']:.6f}")
            print(f"  Consistent: {consistency_check['is_consistent']}")

    n_samples = len(row_indices)
    all_answer_spans = []
    all_hall_spans = []

    for _, row in analysis_df.iterrows():
        answer_raw = row.get(spec.answer_col)
        hall_raw = row.get(spec.hall_col)

        answer_span = None
        if answer_raw is not None:
            parsed = parse_span(answer_raw, spec.inclusive_end)
            if parsed is not None:
                answer_span = SpanSet([parsed])

        hall_spans = None
        if hall_raw is not None:
            hall_spans = parse_span_list(hall_raw, spec.inclusive_end)
            if hall_spans.is_empty():
                hall_spans = None

        all_answer_spans.append(answer_span)
        all_hall_spans.append(hall_spans)

    eval_rows = []
    sample_scores_dict = {"sample_index": analysis_df["sample_index"].values, "label": labels}
    token_counts_dict = {"sample_index": analysis_df["sample_index"].values}

    for variant in tqdm(variant_specs, desc="Computing variants", disable=not spec.verbose):
        spansets = []
        for i in range(n_samples):
            token_len = int(token_lengths[i])
            ss = build_variant_spanset(
                variant,
                token_len,
                all_answer_spans[i],
                all_hall_spans[i],
            )
            spansets.append(ss)

        counts = compute_variant_token_counts(token_store, row_indices, spansets)
        token_counts_dict[variant.name] = counts

        valid_mask = counts > 0
        n_valid = int(np.sum(valid_mask))

        if n_valid < 10:
            if spec.verbose:
                print(f"  Skipping {variant.name}: only {n_valid} valid samples")
            continue

        states, _ = aggregate_states_for_variant(
            token_store,
            row_indices,
            spansets,
            show_progress=False,
        )

        valid_states = ~np.any(np.isnan(states), axis=(1, 2))
        combined_valid = valid_mask & valid_states

        if np.sum(combined_valid) < 10:
            if spec.verbose:
                print(f"  Skipping {variant.name}: insufficient valid states")
            continue

        C = compute_cache(states[combined_valid], eps=spec.eps)
        y_valid = labels[combined_valid]

        scalar_scores, scalar_dirs = scalar_metrics_from_cache(
            C,
            eps=spec.eps,
            disp_min=spec.disp_min,
            ang_min=spec.ang_min,
        )

        for metric_name, scores in scalar_scores.items():
            direction = scalar_dirs[metric_name]

            metric_valid = np.isfinite(scores)
            if np.sum(metric_valid) < 10:
                continue

            ev = evaluate_metric(y_valid[metric_valid], scores[metric_valid], direction)
            au_signed, au_best = auroc_signed_best(y_valid, scores, direction)

            eval_rows.append({
                "variant": variant.name,
                "metric": metric_name,
                "direction": direction.value,
                "auroc": ev["auroc"],
                "auroc_signed": au_signed,
                "auroc_best": au_best,
                "aupr": ev["aupr"],
                "fpr95": ev["fpr95"],
                "n_valid": int(np.sum(metric_valid)),
                "mean_tokens": float(np.mean(counts[combined_valid])),
            })

            if spec.save_sample_scores:
                full_scores = np.full(n_samples, np.nan, dtype=np.float32)
                valid_indices = np.where(combined_valid)[0]
                full_scores[valid_indices] = scores
                sample_scores_dict[f"{variant.name}__{metric_name}"] = full_scores

    span_eval = pd.DataFrame(eval_rows)

    delta_rows = []
    if len(span_eval) > 0:
        full_metrics = span_eval[span_eval["variant"] == "full"].set_index("metric")

        for _, row in span_eval.iterrows():
            if row["variant"] == "full":
                continue

            metric = row["metric"]
            if metric not in full_metrics.index:
                continue

            full_auroc = full_metrics.loc[metric, "auroc"]
            delta = row["auroc"] - full_auroc

            delta_rows.append({
                "variant": row["variant"],
                "metric": metric,
                "full_auroc": full_auroc,
                "variant_auroc": row["auroc"],
                "delta_auroc": delta,
                "relative_delta": delta / (full_auroc + 1e-12),
            })

    span_delta = pd.DataFrame(delta_rows)

    if spec.out_root is None:
        out_dir = Path(spec.run_dir) / "analysis" / "axis2" / spec.model / spec.dataset / spec.language / spec.label_col
    else:
        out_dir = Path(spec.out_root) / spec.model / spec.dataset / spec.language / spec.label_col

    config = {
        "run_dir": spec.run_dir,
        "model": spec.model,
        "dataset": spec.dataset,
        "language": spec.language,
        "label_col": spec.label_col,
        "span_variants": [v.name for v in variant_specs],
        "n_samples": n_samples,
        "n_correct": int(np.sum(labels == 1)),
        "n_incorrect": int(np.sum(labels == 0)),
        "timestamp": datetime.now().isoformat(),
    }

    sample_scores = None
    if spec.save_sample_scores:
        sample_scores = pd.DataFrame(sample_scores_dict)

    token_counts = pd.DataFrame(token_counts_dict)

    save_axis2_results(
        out_dir=out_dir,
        span_eval=span_eval,
        span_delta=span_delta,
        span_quality=span_quality.to_dict(),
        length_eval=length_eval,
        config=config,
        sample_scores=sample_scores,
        token_counts=token_counts,
        consistency_check=consistency_check,
    )

    if spec.verbose:
        print(f"Results saved to {out_dir}")
        print(f"  {len(span_eval)} metric-variant evaluations")
        print(f"  {len(span_delta)} delta comparisons")

    return out_dir