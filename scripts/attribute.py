# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: ltg
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Attribution Analysis: Comparing Signal Strength Across Span Regions
#
# This notebook performs attribution analysis to understand where the predictive signal
# for correctness comes from. The key insight is to compare different span regions
# **on the same sample subset** to enable fair comparison.
#
# ## Analysis Methods
#
# **Method 1 (Subset Analysis)**: Look at samples with hallucination, compute AUROC using hall span features
#
# **Method 2 (Attribution Analysis)**: On the SAME sample subset, compare:
# - `hall_span` → AUROC_hall
# - `non_hall_span` → AUROC_non_hall  
# - `full_span` → AUROC_full
#
# If AUROC_hall >> AUROC_non_hall, the signal primarily comes from hallucination regions.

# %%
import sys
sys.path.insert(0, '..')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve

# Import from ltg package
from ltg.analysis.io import RunStore
from ltg.analysis.types import FilterSpec, MetricDirection
from ltg.analysis.states.token_store import TokenStore
from ltg.analysis.spans.types import SpanSet, TokenSpan
from ltg.analysis.spans.parse import parse_span, parse_span_list
from ltg.analysis.spans.variants import SpanVariantSpec, build_variant_spanset
from ltg.analysis.states.aggregate import aggregate_mean_over_spanset
from ltg.analysis.metrics.axis1_cache import compute_cache
from ltg.analysis.metrics.axis1_metrics import scalar_metrics_from_cache
from ltg.analysis.metrics.evaluate import evaluate_metric

# %% [markdown]
# ## 1. Configuration

# %%
# Configuration - modify these paths as needed
RUN_DIR = "../storage/runs/run_20251217_064837_m1_d7"
MODEL = "Qwen2-7B-Instruct"
DATASET = "gsm8k"  # or "belebele"
LANGUAGE = "en"
LABEL_COL = "is_correct"

# Span parsing config
INCLUSIVE_END = False
ANSWER_COL = "answer_span_tok"
HALL_COL = "hallucination_spans_tok"

# Numerical stability
EPS = 1e-12
DISP_MIN = 1e-6
ANG_MIN = 1e-3

print(f"Configuration:")
print(f"  Run dir: {RUN_DIR}")
print(f"  Model: {MODEL}")
print(f"  Dataset: {DATASET}")
print(f"  Language: {LANGUAGE}")

# %% [markdown]
# ## 2. Load Data

# %%
# Load the run store
filter_spec = FilterSpec(
    require_in_zarr=True,
    verbose=True,
)

store = RunStore.open(
    run_dir=RUN_DIR,
    model=MODEL,
    dataset=DATASET,
    language=LANGUAGE,
    filter_spec=filter_spec,
    label_col=LABEL_COL,
)

print(f"\nLoaded {store.info.n_samples} samples")
print(f"  Correct: {store.info.n_correct}, Incorrect: {store.info.n_incorrect}")
print(f"  Layers: {store.info.n_layers}, Hidden dim: {store.info.hidden_dim}")
print(f"  Accuracy: {store.info.accuracy:.2%}")

# Get token store for per-token hidden states
token_store = store.get_token_store()
token_lengths = store.token_lengths
row_indices = store.row_indices
labels = store.labels
analysis_df = store.analysis_df

# %% [markdown]
# ## 3. Parse Span Information

# %%
def parse_all_spans(
    df: pd.DataFrame,
    inclusive_end: bool = False,
    answer_col: str = "answer_span_tok",
    hall_col: str = "hallucination_spans_tok",
) -> Tuple[List[Optional[SpanSet]], List[Optional[SpanSet]]]:
    """Parse answer and hallucination spans for all samples."""
    all_answer_spans = []
    all_hall_spans = []
    
    for _, row in df.iterrows():
        # Parse answer span
        answer_raw = row.get(answer_col)
        answer_span = None
        if answer_raw is not None and pd.notna(answer_raw):
            parsed = parse_span(answer_raw, inclusive_end)
            if parsed is not None:
                answer_span = SpanSet([parsed])
        all_answer_spans.append(answer_span)
        
        # Parse hallucination spans
        hall_raw = row.get(hall_col)
        hall_spans = None
        if hall_raw is not None and pd.notna(hall_raw):
            hall_spans = parse_span_list(hall_raw, inclusive_end)
            if hall_spans.is_empty():
                hall_spans = None
        all_hall_spans.append(hall_spans)
    
    return all_answer_spans, all_hall_spans

# Parse spans
all_answer_spans, all_hall_spans = parse_all_spans(
    analysis_df,
    inclusive_end=INCLUSIVE_END,
    answer_col=ANSWER_COL,
    hall_col=HALL_COL,
)

# Compute statistics
n_samples = len(analysis_df)
n_has_answer = sum(1 for s in all_answer_spans if s is not None)
n_has_hall = sum(1 for s in all_hall_spans if s is not None)

print(f"\nSpan statistics:")
print(f"  Total samples: {n_samples}")
print(f"  Samples with answer span: {n_has_answer} ({n_has_answer/n_samples*100:.1f}%)")
print(f"  Samples with hallucination span: {n_has_hall} ({n_has_hall/n_samples*100:.1f}%)")

# %% [markdown]
# ## 4. Define Sample Subsets for Attribution Analysis

# %%
# Create masks for different sample subsets
has_hall_mask = np.array([s is not None for s in all_hall_spans])
has_answer_mask = np.array([s is not None for s in all_answer_spans])

# Key subset: samples that have hallucination spans
hall_sample_indices = np.where(has_hall_mask)[0]

# Additional subsets for comparison
answer_sample_indices = np.where(has_answer_mask)[0]
both_mask = has_hall_mask & has_answer_mask
both_sample_indices = np.where(both_mask)[0]

print(f"Sample subsets:")
print(f"  Has hallucination span: {len(hall_sample_indices)}")
print(f"  Has answer span: {len(answer_sample_indices)}")
print(f"  Has both: {len(both_sample_indices)}")

# Check label distribution in hall subset
if len(hall_sample_indices) > 0:
    hall_labels = labels[hall_sample_indices]
    print(f"\nLabel distribution in hallucination subset:")
    print(f"  Correct: {np.sum(hall_labels == 1)} ({np.mean(hall_labels == 1)*100:.1f}%)")
    print(f"  Incorrect: {np.sum(hall_labels == 0)} ({np.mean(hall_labels == 0)*100:.1f}%)")

# %% [markdown]
# ## 5. Compute Hidden States for Different Span Variants

# %%
@dataclass
class VariantData:
    """Stores computed data for a span variant."""
    name: str
    states: np.ndarray  # (n_samples, n_layers, hidden_dim)
    token_counts: np.ndarray  # (n_samples,)
    valid_mask: np.ndarray  # (n_samples,) boolean

def compute_variant_states(
    token_store: TokenStore,
    row_indices: np.ndarray,
    token_lengths: np.ndarray,
    all_answer_spans: List[Optional[SpanSet]],
    all_hall_spans: List[Optional[SpanSet]],
    variant_name: str,
    show_progress: bool = True,
) -> VariantData:
    """Compute aggregated hidden states for a specific span variant."""
    n_samples = len(row_indices)
    n_layers = token_store.n_layers
    hidden_dim = token_store.hidden_dim
    
    states = np.zeros((n_samples, n_layers, hidden_dim), dtype=np.float32)
    token_counts = np.zeros(n_samples, dtype=np.int32)
    valid_mask = np.zeros(n_samples, dtype=bool)
    
    # Build variant spec
    variant_spec = SpanVariantSpec(variant_name, variant_name)
    
    iterator = range(n_samples)
    if show_progress:
        iterator = tqdm(iterator, desc=f"Computing {variant_name}")
    
    for i in iterator:
        token_len = int(token_lengths[i])
        answer_span = all_answer_spans[i]
        hall_spans = all_hall_spans[i]
        
        # Build spanset for this variant
        spanset = build_variant_spanset(
            variant_spec,
            token_len,
            answer_span,
            hall_spans,
        )
        
        if spanset.is_empty():
            continue
        
        # Compute token count
        total_tokens = 0
        for span in spanset.spans:
            start = max(0, min(span.start, token_len))
            end = max(start, min(span.end, token_len))
            total_tokens += end - start
        token_counts[i] = total_tokens
        
        if total_tokens == 0:
            continue
        
        # Aggregate hidden states
        row = int(row_indices[i])
        mean_state, count = aggregate_mean_over_spanset(token_store, row, spanset)
        
        if count > 0 and not np.any(np.isnan(mean_state)):
            states[i] = mean_state
            valid_mask[i] = True
    
    return VariantData(
        name=variant_name,
        states=states,
        token_counts=token_counts,
        valid_mask=valid_mask,
    )

# %%
# Define variants to compute
VARIANTS_TO_COMPUTE = [
    "full",           # Full response
    "hall",           # Hallucination regions only
    "non_hall",       # Non-hallucination regions
    "answer",         # Answer region
    "outside_answer", # Outside answer region
    "before_answer",  # Before answer (reasoning)
    "after_answer",   # After answer
]

# Compute states for each variant
variant_data: Dict[str, VariantData] = {}

print("Computing hidden states for each variant...")
for variant_name in VARIANTS_TO_COMPUTE:
    print(f"\nProcessing variant: {variant_name}")
    variant_data[variant_name] = compute_variant_states(
        token_store=token_store,
        row_indices=row_indices,
        token_lengths=token_lengths,
        all_answer_spans=all_answer_spans,
        all_hall_spans=all_hall_spans,
        variant_name=variant_name,
        show_progress=True,
    )
    
    vd = variant_data[variant_name]
    print(f"  Valid samples: {vd.valid_mask.sum()}/{n_samples}")
    print(f"  Mean token count: {vd.token_counts[vd.valid_mask].mean():.1f}")

# %% [markdown]
# ## 6. Compute Trajectory Metrics for Each Variant

# %%
def compute_metrics_for_variant(
    variant_data: VariantData,
    eps: float = 1e-12,
    disp_min: float = 1e-6,
    ang_min: float = 1e-3,
) -> Tuple[Dict[str, np.ndarray], Dict[str, MetricDirection]]:
    """Compute trajectory metrics for a variant's hidden states."""
    
    # Filter to valid samples for cache computation
    valid_states = variant_data.states[variant_data.valid_mask]
    
    if len(valid_states) < 10:
        return {}, {}
    
    # Compute trajectory cache
    C = compute_cache(valid_states, eps=eps)
    
    # Compute scalar metrics
    scores, directions = scalar_metrics_from_cache(
        C,
        eps=eps,
        disp_min=disp_min,
        ang_min=ang_min,
    )
    
    # Expand back to full sample indices
    full_scores = {}
    n_samples = len(variant_data.valid_mask)
    valid_indices = np.where(variant_data.valid_mask)[0]
    
    for metric_name, metric_scores in scores.items():
        full_array = np.full(n_samples, np.nan, dtype=np.float32)
        full_array[valid_indices] = metric_scores
        full_scores[metric_name] = full_array
    
    return full_scores, directions

# %%
# Compute metrics for each variant
variant_metrics: Dict[str, Dict[str, np.ndarray]] = {}
metric_directions: Dict[str, MetricDirection] = {}

print("Computing trajectory metrics for each variant...")
for variant_name, vd in variant_data.items():
    print(f"  Processing {variant_name}...")
    scores, directions = compute_metrics_for_variant(
        vd,
        eps=EPS,
        disp_min=DISP_MIN,
        ang_min=ANG_MIN,
    )
    variant_metrics[variant_name] = scores
    
    # Store directions (should be consistent across variants)
    if not metric_directions:
        metric_directions = directions

print(f"\nComputed {len(metric_directions)} metrics")
print(f"Sample metrics: {list(metric_directions.keys())[:10]}")

# %% [markdown]
# ## 7. Attribution Analysis: Compare Variants on Same Sample Subset

# %%
def compute_auroc_on_subset(
    scores: np.ndarray,
    labels: np.ndarray,
    subset_mask: np.ndarray,
    direction: MetricDirection,
) -> Optional[float]:
    """Compute AUROC for a metric on a specific sample subset."""
    # Apply subset mask
    subset_scores = scores[subset_mask]
    subset_labels = labels[subset_mask]
    
    # Filter NaN values
    valid = np.isfinite(subset_scores)
    if valid.sum() < 10:
        return None
    
    valid_scores = subset_scores[valid]
    valid_labels = subset_labels[valid]
    
    # Check if we have both classes
    if len(np.unique(valid_labels)) < 2:
        return None
    
    # Flip sign if lower is better
    if direction == MetricDirection.LOWER_BETTER:
        valid_scores = -valid_scores
    
    try:
        auroc = roc_auc_score(valid_labels, valid_scores)
        return float(auroc)
    except Exception:
        return None

def attribution_analysis(
    variant_metrics: Dict[str, Dict[str, np.ndarray]],
    metric_directions: Dict[str, MetricDirection],
    labels: np.ndarray,
    subset_mask: np.ndarray,
    variants_to_compare: List[str],
    metrics_to_analyze: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Perform attribution analysis: compare different variants ON THE SAME SAMPLE SUBSET.
    
    This is the key analysis - by comparing on the same samples, we can see
    which span region carries more predictive signal.
    """
    results = []
    
    if metrics_to_analyze is None:
        metrics_to_analyze = list(metric_directions.keys())
    
    for metric_name in metrics_to_analyze:
        direction = metric_directions.get(metric_name, MetricDirection.HIGHER_BETTER)
        
        for variant_name in variants_to_compare:
            if variant_name not in variant_metrics:
                continue
            
            if metric_name not in variant_metrics[variant_name]:
                continue
            
            scores = variant_metrics[variant_name][metric_name]
            auroc = compute_auroc_on_subset(scores, labels, subset_mask, direction)
            
            if auroc is not None:
                # Count valid samples in subset
                valid_in_subset = np.sum(
                    subset_mask & np.isfinite(scores)
                )
                
                results.append({
                    'metric': metric_name,
                    'variant': variant_name,
                    'auroc': auroc,
                    'n_valid': valid_in_subset,
                    'direction': direction.value,
                })
    
    return pd.DataFrame(results)

# %%
# Key metrics to focus on
KEY_METRICS = [
    'z_mag', 'z_ang', 'path_length',
    'coe_r', 'coe_c', 'efficiency',
    'mean_step_mag', 'mean_step_ang',
    'curvature_mean', 'curvature_mean_scaled',
    'norm_cv', 'norm_drift_signed',
    'state_angle_pi_mean', 'turn_angle_pi_mean',
    'backtrack_frac', 'backtrack_ratio',
    'radial_signed_ratio', 'tangential_ratio',
]

# Variants to compare
COMPARE_VARIANTS = ['full', 'hall', 'non_hall', 'answer', 'outside_answer', 'before_answer']

# %% [markdown]
# ### 7.1 Attribution Analysis on Hallucination Subset

# %%
print("="*70)
print("ATTRIBUTION ANALYSIS ON HALLUCINATION SUBSET")
print("="*70)
print(f"\nAnalyzing {has_hall_mask.sum()} samples that have hallucination spans")
print("Comparing signal strength across different span regions on THE SAME samples\n")

# Run attribution analysis on hall subset
hall_attribution = attribution_analysis(
    variant_metrics=variant_metrics,
    metric_directions=metric_directions,
    labels=labels,
    subset_mask=has_hall_mask,
    variants_to_compare=COMPARE_VARIANTS,
    metrics_to_analyze=KEY_METRICS,
)

# Create pivot table for easy comparison
if len(hall_attribution) > 0:
    hall_pivot = hall_attribution.pivot(
        index='metric',
        columns='variant',
        values='auroc'
    )
    
    # Sort by best full auroc
    if 'full' in hall_pivot.columns:
        hall_pivot = hall_pivot.sort_values('full', ascending=False)
    
    print("AUROC comparison across variants (on hallucination subset):")
    print("-"*70)
    print(hall_pivot.round(3).to_string())

# %%
# Compute key comparisons
def compute_attribution_deltas(pivot_df: pd.DataFrame) -> pd.DataFrame:
    """Compute key delta comparisons between variants."""
    deltas = []
    
    for metric in pivot_df.index:
        row = pivot_df.loc[metric]
        
        # hall vs non_hall
        if 'hall' in row and 'non_hall' in row:
            if pd.notna(row['hall']) and pd.notna(row['non_hall']):
                deltas.append({
                    'metric': metric,
                    'comparison': 'hall - non_hall',
                    'delta': row['hall'] - row['non_hall'],
                    'hall_auroc': row['hall'],
                    'baseline_auroc': row['non_hall'],
                })
        
        # hall vs full
        if 'hall' in row and 'full' in row:
            if pd.notna(row['hall']) and pd.notna(row['full']):
                deltas.append({
                    'metric': metric,
                    'comparison': 'hall - full',
                    'delta': row['hall'] - row['full'],
                    'hall_auroc': row['hall'],
                    'baseline_auroc': row['full'],
                })
        
        # answer vs outside_answer
        if 'answer' in row and 'outside_answer' in row:
            if pd.notna(row['answer']) and pd.notna(row['outside_answer']):
                deltas.append({
                    'metric': metric,
                    'comparison': 'answer - outside',
                    'delta': row['answer'] - row['outside_answer'],
                    'hall_auroc': row['answer'],
                    'baseline_auroc': row['outside_answer'],
                })
    
    return pd.DataFrame(deltas)

# %%
if len(hall_attribution) > 0:
    hall_deltas = compute_attribution_deltas(hall_pivot)
    
    print("\n" + "="*70)
    print("KEY ATTRIBUTION COMPARISONS")
    print("="*70)
    
    # hall vs non_hall
    hall_vs_nonhall = hall_deltas[hall_deltas['comparison'] == 'hall - non_hall']
    if len(hall_vs_nonhall) > 0:
        print("\n[1] HALL vs NON_HALL (Where does signal come from?)")
        print("-"*50)
        sorted_df = hall_vs_nonhall.sort_values('delta', ascending=False)
        for _, row in sorted_df.head(10).iterrows():
            delta = row['delta']
            signal = "→ Signal in HALL" if delta > 0.05 else ("→ Signal in NON_HALL" if delta < -0.05 else "→ Distributed")
            print(f"  {row['metric']:25s}: Δ={delta:+.3f}  (hall={row['hall_auroc']:.3f}, non_hall={row['baseline_auroc']:.3f})  {signal}")
    
    # Summary statistics
    if len(hall_vs_nonhall) > 0:
        mean_delta = hall_vs_nonhall['delta'].mean()
        n_hall_better = (hall_vs_nonhall['delta'] > 0.05).sum()
        n_nonhall_better = (hall_vs_nonhall['delta'] < -0.05).sum()
        
        print(f"\n  Summary: Mean Δ = {mean_delta:+.3f}")
        print(f"  Metrics where hall is better (Δ>0.05): {n_hall_better}")
        print(f"  Metrics where non_hall is better (Δ<-0.05): {n_nonhall_better}")

# %% [markdown]
# ### 7.2 Visualization

# %%
def plot_attribution_comparison(
    pivot_df: pd.DataFrame,
    title: str,
    top_n: int = 15,
):
    """Create visualization comparing variants across metrics."""
    
    # Select top metrics by full AUROC
    if 'full' in pivot_df.columns:
        top_metrics = pivot_df.nlargest(top_n, 'full').index.tolist()
    else:
        top_metrics = pivot_df.index[:top_n].tolist()
    
    plot_df = pivot_df.loc[top_metrics]
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Left: Heatmap
    ax1 = axes[0]
    sns.heatmap(
        plot_df,
        annot=True,
        fmt='.3f',
        cmap='RdYlBu_r',
        center=0.5,
        vmin=0.3,
        vmax=0.9,
        ax=ax1,
        cbar_kws={'label': 'AUROC'}
    )
    ax1.set_title(f'{title}\nAUROC Heatmap', fontsize=12)
    ax1.set_xlabel('Span Variant')
    ax1.set_ylabel('Metric')
    
    # Right: Bar comparison for top metric
    ax2 = axes[1]
    
    # Get the best metric
    if 'full' in plot_df.columns:
        best_metric = plot_df['full'].idxmax()
    else:
        best_metric = plot_df.iloc[0].name
    
    metric_row = plot_df.loc[best_metric].dropna()
    variants = metric_row.index.tolist()
    aurocs = metric_row.values
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(variants)))
    bars = ax2.bar(variants, aurocs, color=colors, edgecolor='black', alpha=0.8)
    
    # Add value labels
    for bar, auroc in zip(bars, aurocs):
        ax2.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.01,
            f'{auroc:.3f}',
            ha='center',
            va='bottom',
            fontsize=10,
            fontweight='bold'
        )
    
    ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Random')
    ax2.set_ylim(0, 1)
    ax2.set_ylabel('AUROC', fontsize=12)
    ax2.set_title(f'Best Metric: {best_metric}', fontsize=12)
    ax2.set_xticklabels(variants, rotation=45, ha='right')
    ax2.grid(True, axis='y', alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('attribution_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return fig

# %%
if len(hall_attribution) > 0:
    fig = plot_attribution_comparison(
        hall_pivot,
        title=f"Attribution Analysis on Hallucination Subset\n({has_hall_mask.sum()} samples)",
        top_n=12,
    )

# %% [markdown]
# ### 7.3 Detailed Comparison: hall vs non_hall

# %%
def plot_hall_vs_nonhall_detailed(
    variant_metrics: Dict[str, Dict[str, np.ndarray]],
    metric_directions: Dict[str, MetricDirection],
    labels: np.ndarray,
    subset_mask: np.ndarray,
    metric_name: str,
):
    """Create detailed comparison plot for hall vs non_hall."""
    
    if 'hall' not in variant_metrics or 'non_hall' not in variant_metrics:
        print("hall or non_hall variant not available")
        return
    
    if metric_name not in variant_metrics['hall'] or metric_name not in variant_metrics['non_hall']:
        print(f"Metric {metric_name} not available")
        return
    
    hall_scores = variant_metrics['hall'][metric_name]
    nonhall_scores = variant_metrics['non_hall'][metric_name]
    direction = metric_directions.get(metric_name, MetricDirection.HIGHER_BETTER)
    
    # Get subset data
    subset_idx = np.where(subset_mask)[0]
    
    # Filter valid samples (valid for BOTH variants)
    valid = (
        subset_mask & 
        np.isfinite(hall_scores) & 
        np.isfinite(nonhall_scores)
    )
    
    if valid.sum() < 10:
        print(f"Not enough valid samples for {metric_name}")
        return
    
    hall_valid = hall_scores[valid]
    nonhall_valid = nonhall_scores[valid]
    labels_valid = labels[valid]
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Distribution comparison
    ax1 = axes[0, 0]
    correct_mask = labels_valid == 1
    
    ax1.hist(hall_valid[correct_mask], bins=30, alpha=0.5, label='Correct (hall)', color='blue')
    ax1.hist(hall_valid[~correct_mask], bins=30, alpha=0.5, label='Incorrect (hall)', color='red')
    ax1.axvline(np.median(hall_valid[correct_mask]), color='blue', linestyle='--')
    ax1.axvline(np.median(hall_valid[~correct_mask]), color='red', linestyle='--')
    ax1.set_xlabel(metric_name)
    ax1.set_ylabel('Count')
    ax1.set_title('Distribution: Hall Span')
    ax1.legend()
    
    ax2 = axes[0, 1]
    ax2.hist(nonhall_valid[correct_mask], bins=30, alpha=0.5, label='Correct (non_hall)', color='blue')
    ax2.hist(nonhall_valid[~correct_mask], bins=30, alpha=0.5, label='Incorrect (non_hall)', color='red')
    ax2.axvline(np.median(nonhall_valid[correct_mask]), color='blue', linestyle='--')
    ax2.axvline(np.median(nonhall_valid[~correct_mask]), color='red', linestyle='--')
    ax2.set_xlabel(metric_name)
    ax2.set_ylabel('Count')
    ax2.set_title('Distribution: Non-Hall Span')
    ax2.legend()
    
    # 2. ROC curves
    ax3 = axes[1, 0]
    
    # Flip if needed
    hall_for_roc = -hall_valid if direction == MetricDirection.LOWER_BETTER else hall_valid
    nonhall_for_roc = -nonhall_valid if direction == MetricDirection.LOWER_BETTER else nonhall_valid
    
    fpr_hall, tpr_hall, _ = roc_curve(labels_valid, hall_for_roc)
    fpr_nonhall, tpr_nonhall, _ = roc_curve(labels_valid, nonhall_for_roc)
    
    auroc_hall = roc_auc_score(labels_valid, hall_for_roc)
    auroc_nonhall = roc_auc_score(labels_valid, nonhall_for_roc)
    
    ax3.plot(fpr_hall, tpr_hall, label=f'Hall (AUROC={auroc_hall:.3f})', color='purple', linewidth=2)
    ax3.plot(fpr_nonhall, tpr_nonhall, label=f'Non-Hall (AUROC={auroc_nonhall:.3f})', color='green', linewidth=2)
    ax3.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax3.set_xlabel('False Positive Rate')
    ax3.set_ylabel('True Positive Rate')
    ax3.set_title(f'ROC Curves for {metric_name}')
    ax3.legend(loc='lower right')
    ax3.grid(True, alpha=0.3)
    
    # 3. Scatter: hall vs non_hall
    ax4 = axes[1, 1]
    scatter = ax4.scatter(
        hall_valid,
        nonhall_valid,
        c=labels_valid,
        cmap='coolwarm',
        alpha=0.6,
        edgecolors='black',
        linewidth=0.5,
    )
    ax4.plot([hall_valid.min(), hall_valid.max()], [hall_valid.min(), hall_valid.max()], 'k--', alpha=0.5)
    ax4.set_xlabel(f'{metric_name} (Hall)')
    ax4.set_ylabel(f'{metric_name} (Non-Hall)')
    ax4.set_title('Hall vs Non-Hall Scores\n(Blue=Correct, Red=Incorrect)')
    plt.colorbar(scatter, ax=ax4, label='Label')
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(f'Detailed Attribution Analysis: {metric_name}\nΔAUROC = {auroc_hall - auroc_nonhall:+.3f}', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'attribution_detail_{metric_name}.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print summary
    print(f"\n{metric_name} Attribution Summary:")
    print(f"  AUROC (hall): {auroc_hall:.3f}")
    print(f"  AUROC (non_hall): {auroc_nonhall:.3f}")
    print(f"  Delta: {auroc_hall - auroc_nonhall:+.3f}")
    
    if auroc_hall - auroc_nonhall > 0.1:
        print(f"  → Strong signal from HALLUCINATION regions")
    elif auroc_hall - auroc_nonhall < -0.1:
        print(f"  → Strong signal from NON-HALLUCINATION regions")
    else:
        print(f"  → Signal distributed across regions")

# %%
# Plot detailed comparison for top metrics
if len(hall_attribution) > 0:
    # Find metrics with largest hall vs non_hall delta
    hall_vs_nonhall = hall_deltas[hall_deltas['comparison'] == 'hall - non_hall']
    if len(hall_vs_nonhall) > 0:
        top_delta_metric = hall_vs_nonhall.nlargest(1, 'delta')['metric'].values[0]
        print(f"Analyzing metric with largest hall advantage: {top_delta_metric}")
        plot_hall_vs_nonhall_detailed(
            variant_metrics,
            metric_directions,
            labels,
            has_hall_mask,
            top_delta_metric,
        )

# %% [markdown]
# ### 7.4 Control Analysis: Full Dataset Comparison

# %%
print("\n" + "="*70)
print("CONTROL: ATTRIBUTION ON FULL DATASET")
print("="*70)
print(f"\nFor comparison, analyzing ALL {n_samples} samples\n")

# Run on full dataset
full_mask = np.ones(n_samples, dtype=bool)

full_attribution = attribution_analysis(
    variant_metrics=variant_metrics,
    metric_directions=metric_directions,
    labels=labels,
    subset_mask=full_mask,
    variants_to_compare=COMPARE_VARIANTS,
    metrics_to_analyze=KEY_METRICS,
)

if len(full_attribution) > 0:
    full_pivot = full_attribution.pivot(
        index='metric',
        columns='variant',
        values='auroc'
    )
    
    if 'full' in full_pivot.columns:
        full_pivot = full_pivot.sort_values('full', ascending=False)
    
    print("AUROC comparison across variants (full dataset):")
    print("-"*70)
    print(full_pivot.round(3).head(15).to_string())

# %% [markdown]
# ## 8. Summary and Conclusions

# %%
print("\n" + "="*70)
print("ATTRIBUTION ANALYSIS SUMMARY")
print("="*70)

if len(hall_attribution) > 0 and len(hall_vs_nonhall) > 0:
    print(f"\nDataset: {DATASET}")
    print(f"Model: {MODEL}")
    print(f"Total samples: {n_samples}")
    print(f"Samples with hallucination: {has_hall_mask.sum()}")
    
    # Key findings
    mean_delta = hall_vs_nonhall['delta'].mean()
    best_hall_metric = hall_vs_nonhall.nlargest(1, 'delta').iloc[0]
    worst_hall_metric = hall_vs_nonhall.nsmallest(1, 'delta').iloc[0]
    
    print(f"\n--- Key Findings (hall vs non_hall) ---")
    print(f"Mean AUROC difference: {mean_delta:+.3f}")
    print(f"Best metric for hall: {best_hall_metric['metric']} (Δ={best_hall_metric['delta']:+.3f})")
    print(f"Best metric for non_hall: {worst_hall_metric['metric']} (Δ={worst_hall_metric['delta']:+.3f})")
    
    print(f"\n--- Interpretation ---")
    if mean_delta > 0.05:
        print("→ On average, HALLUCINATION regions carry more predictive signal")
        print("  This suggests model errors are detectable in the hallucination spans")
    elif mean_delta < -0.05:
        print("→ On average, NON-HALLUCINATION regions carry more predictive signal")
        print("  This suggests error signals appear outside hallucination spans")
    else:
        print("→ Signal is roughly DISTRIBUTED across regions")
        print("  No clear dominance of hallucination vs non-hallucination spans")

# %%
# Save results
results_dir = Path(f"attribution_results_{DATASET}_{MODEL}")
results_dir.mkdir(exist_ok=True)

if len(hall_attribution) > 0:
    hall_attribution.to_csv(results_dir / "hall_subset_attribution.csv", index=False)
    hall_pivot.to_csv(results_dir / "hall_subset_pivot.csv")
    
if len(hall_deltas) > 0:
    hall_deltas.to_csv(results_dir / "attribution_deltas.csv", index=False)

if len(full_attribution) > 0:
    full_attribution.to_csv(results_dir / "full_dataset_attribution.csv", index=False)

print(f"\nResults saved to {results_dir}/")

# %% [markdown]
# ## 9. Additional Analysis: Per-Sample Attribution

# %%
def compute_per_sample_attribution(
    variant_metrics: Dict[str, Dict[str, np.ndarray]],
    metric_name: str,
    sample_indices: np.ndarray,
) -> pd.DataFrame:
    """Get per-sample scores for different variants."""
    records = []
    
    for i in sample_indices:
        record = {'sample_idx': i}
        for variant_name, metrics in variant_metrics.items():
            if metric_name in metrics:
                record[f'{variant_name}_score'] = metrics[metric_name][i]
        records.append(record)
    
    return pd.DataFrame(records)

# %%
# Analyze individual samples
if len(hall_sample_indices) > 0:
    # Pick a good metric
    best_metric = 'coe_c' if 'coe_c' in metric_directions else list(metric_directions.keys())[0]
    
    per_sample_df = compute_per_sample_attribution(
        variant_metrics,
        best_metric,
        hall_sample_indices[:100],  # First 100 hall samples
    )
    
    # Add labels
    per_sample_df['label'] = labels[hall_sample_indices[:100]]
    
    print(f"\nPer-sample {best_metric} scores (first 10 hall samples):")
    print(per_sample_df.head(10).to_string())
    
    # Check correlation between hall and non_hall scores
    if 'hall_score' in per_sample_df.columns and 'non_hall_score' in per_sample_df.columns:
        valid = per_sample_df.dropna(subset=['hall_score', 'non_hall_score'])
        if len(valid) > 10:
            corr = valid['hall_score'].corr(valid['non_hall_score'])
            print(f"\nCorrelation between hall and non_hall scores: {corr:.3f}")

# %%
print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)

# %%
# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: ltg
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Trajectory Metric Distribution Analysis
# 
# ## 核心问题
# 
# 比较具体的 trajectory metrics 在不同群组间的分布差异：
# 
# | 群组 | 描述 |
# |------|------|
# | **Correct (full)** | 正确样本的完整回答 |
# | **Incorrect (full)** | 错误样本的完整回答 |
# | **Incorrect (hall)** | 错误样本的 hallucination 区域 |
# | **Incorrect (non_hall)** | 错误样本的非 hallucination 区域 |
# 
# 对于每个 metric (z_mag, efficiency, angle_mean, ...)，比较这些分布。

# %%
import sys
sys.path.insert(0, '..')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
from tqdm import tqdm
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from ltg.analysis.io import RunStore
from ltg.analysis.types import FilterSpec, MetricDirection
from ltg.analysis.states.token_store import TokenStore
from ltg.analysis.spans.types import SpanSet
from ltg.analysis.spans.parse import parse_span, parse_span_list
from ltg.analysis.spans.variants import SpanVariantSpec, build_variant_spanset
from ltg.analysis.states.aggregate import aggregate_mean_over_spanset
from ltg.analysis.metrics.axis1_cache import compute_cache
from ltg.analysis.metrics.axis1_metrics import scalar_metrics_from_cache

# %% [markdown]
# ## 1. Load Data

# %%
RUN_DIR = "../storage/runs/run_20251217_064837_m1_d7"
MODEL = "Qwen2-7B-Instruct"
DATASET = "gsm8k"
LANGUAGE = "en"

INCLUSIVE_END = False
ANSWER_COL = "answer_span_tok"
HALL_COL = "hallucination_spans_tok"
EPS = 1e-12

print(f"Dataset: {DATASET}, Model: {MODEL}")

# %%
filter_spec = FilterSpec(require_in_zarr=True, verbose=True)
store = RunStore.open(
    run_dir=RUN_DIR, model=MODEL, dataset=DATASET,
    language=LANGUAGE, filter_spec=filter_spec, label_col="is_correct"
)

print(f"\nLoaded {store.info.n_samples} samples")
print(f"  Correct: {store.info.n_correct}, Incorrect: {store.info.n_incorrect}")

token_store = store.get_token_store()
token_lengths = store.token_lengths
row_indices = store.row_indices
labels = store.labels
analysis_df = store.analysis_df
n_samples = len(analysis_df)

# %% [markdown]
# ## 2. Parse Spans

# %%
def parse_all_spans(df, inclusive_end=False, answer_col="answer_span_tok", hall_col="hallucination_spans_tok"):
    all_answer_spans = []
    all_hall_spans = []
    
    for _, row in df.iterrows():
        answer_raw = row.get(answer_col)
        answer_span = None
        if answer_raw is not None and pd.notna(answer_raw):
            parsed = parse_span(answer_raw, inclusive_end)
            if parsed is not None:
                answer_span = SpanSet([parsed])
        all_answer_spans.append(answer_span)
        
        hall_raw = row.get(hall_col)
        hall_spans = None
        if hall_raw is not None and pd.notna(hall_raw):
            hall_spans = parse_span_list(hall_raw, inclusive_end)
            if hall_spans.is_empty():
                hall_spans = None
        all_hall_spans.append(hall_spans)
    
    return all_answer_spans, all_hall_spans

all_answer_spans, all_hall_spans = parse_all_spans(analysis_df, INCLUSIVE_END, ANSWER_COL, HALL_COL)
has_hall_mask = np.array([s is not None for s in all_hall_spans])

print(f"Has hallucination: {has_hall_mask.sum()}")

# %% [markdown]
# ## 3. 定义要分析的群组
# 
# ```
# Group 1: Correct samples → full span → "正常基准"
# Group 2: Incorrect samples (with hall) → full span
# Group 3: Incorrect samples (with hall) → hall span only
# Group 4: Incorrect samples (with hall) → non_hall span only
# ```

# %%
# Define sample groups
correct_mask = labels == 1
incorrect_mask = labels == 0
incorrect_with_hall = incorrect_mask & has_hall_mask

print(f"Group sizes:")
print(f"  Correct: {correct_mask.sum()}")
print(f"  Incorrect: {incorrect_mask.sum()}")
print(f"  Incorrect + has_hall: {incorrect_with_hall.sum()}")

# %% [markdown]
# ## 4. 为每个群组计算 Trajectory Metrics

# %%
def compute_states_for_group(
    indices: np.ndarray,
    variant_name: str,
    token_store: TokenStore,
    row_indices: np.ndarray,
    token_lengths: np.ndarray,
    all_answer_spans: List,
    all_hall_spans: List,
) -> np.ndarray:
    """Compute hidden states for a group of samples with a specific variant."""
    
    n_layers = token_store.n_layers
    hidden_dim = token_store.hidden_dim
    
    states_list = []
    valid_indices = []
    
    for i in tqdm(indices, desc=f"Computing {variant_name}"):
        row_idx = int(row_indices[i])
        token_len = int(token_lengths[i])
        answer_span = all_answer_spans[i]
        hall_spans = all_hall_spans[i]
        
        variant_spec = SpanVariantSpec(variant_name, variant_name)
        spanset = build_variant_spanset(variant_spec, token_len, answer_span, hall_spans)
        
        if spanset.is_empty():
            continue
        
        mean_state, count = aggregate_mean_over_spanset(token_store, row_idx, spanset)
        
        if count > 0 and not np.any(np.isnan(mean_state)):
            states_list.append(mean_state)
            valid_indices.append(i)
    
    if not states_list:
        return np.array([]), np.array([])
    
    return np.stack(states_list), np.array(valid_indices)


def compute_trajectory_metrics(states: np.ndarray) -> pd.DataFrame:
    """Compute trajectory metrics for a batch of states."""
    
    if len(states) == 0:
        return pd.DataFrame()
    
    # Use the existing cache computation
    C = compute_cache(states, eps=EPS)
    scores, directions = scalar_metrics_from_cache(C, eps=EPS)
    
    # Convert to DataFrame
    df = pd.DataFrame(scores)
    return df, directions

# %%
# Compute for each group
print("\n" + "="*60)
print("Computing trajectory metrics for each group...")
print("="*60)

groups = {}

# Group 1: Correct → full
print("\n[Group 1] Correct samples, full span")
correct_indices = np.where(correct_mask)[0]
states, valid_idx = compute_states_for_group(
    correct_indices, 'full',
    token_store, row_indices, token_lengths,
    all_answer_spans, all_hall_spans
)
if len(states) > 0:
    metrics_df, directions = compute_trajectory_metrics(states)
    metrics_df['group'] = 'correct_full'
    metrics_df['sample_idx'] = valid_idx
    groups['correct_full'] = metrics_df
    print(f"  Valid samples: {len(metrics_df)}")

# Group 2: Incorrect+hall → full
print("\n[Group 2] Incorrect samples (with hall), full span")
incorrect_hall_indices = np.where(incorrect_with_hall)[0]
states, valid_idx = compute_states_for_group(
    incorrect_hall_indices, 'full',
    token_store, row_indices, token_lengths,
    all_answer_spans, all_hall_spans
)
if len(states) > 0:
    metrics_df, _ = compute_trajectory_metrics(states)
    metrics_df['group'] = 'incorrect_full'
    metrics_df['sample_idx'] = valid_idx
    groups['incorrect_full'] = metrics_df
    print(f"  Valid samples: {len(metrics_df)}")

# Group 3: Incorrect+hall → hall span only
print("\n[Group 3] Incorrect samples, hall span only")
states, valid_idx = compute_states_for_group(
    incorrect_hall_indices, 'hall',
    token_store, row_indices, token_lengths,
    all_answer_spans, all_hall_spans
)
if len(states) > 0:
    metrics_df, _ = compute_trajectory_metrics(states)
    metrics_df['group'] = 'incorrect_hall'
    metrics_df['sample_idx'] = valid_idx
    groups['incorrect_hall'] = metrics_df
    print(f"  Valid samples: {len(metrics_df)}")

# Group 4: Incorrect+hall → non_hall span
print("\n[Group 4] Incorrect samples, non-hall span only")
states, valid_idx = compute_states_for_group(
    incorrect_hall_indices, 'non_hall',
    token_store, row_indices, token_lengths,
    all_answer_spans, all_hall_spans
)
if len(states) > 0:
    metrics_df, _ = compute_trajectory_metrics(states)
    metrics_df['group'] = 'incorrect_nonhall'
    metrics_df['sample_idx'] = valid_idx
    groups['incorrect_nonhall'] = metrics_df
    print(f"  Valid samples: {len(metrics_df)}")

# %%
# Combine all groups
all_metrics = pd.concat(groups.values(), ignore_index=True)
print(f"\nTotal records: {len(all_metrics)}")
print(f"Groups: {all_metrics['group'].value_counts().to_dict()}")

# %% [markdown]
# ## 5. 分布比较分析
# 
# 对每个 metric，比较各群组的分布

# %%
# Key metrics to analyze
KEY_METRICS = [
    'z_mag',           # 净位移幅度
    'z_ang',           # 端到端角度
    'path_length',     # 路径长度
    'efficiency',      # 路径效率 = z_mag / path_length
    'mean_step_mag',   # 平均步长
    'mean_step_ang',   # 平均步间角度
    'coe_r',           # Chain of Embedding ratio
    'coe_c',           # Chain of Embedding complex
    'curvature_mean',  # 平均曲率
    'norm_cv',         # 范数变异系数
    'state_angle_pi_mean',  # 状态角均值
    'turn_angle_pi_mean',   # 转角均值
]

# Filter to available metrics
available_metrics = [m for m in KEY_METRICS if m in all_metrics.columns]
print(f"Available metrics: {available_metrics}")

# %% [markdown]
# ### 5.1 统计摘要

# %%
print("="*70)
print("DISTRIBUTION STATISTICS BY GROUP")
print("="*70)

summary_records = []

for metric in available_metrics:
    for group_name in ['correct_full', 'incorrect_full', 'incorrect_hall', 'incorrect_nonhall']:
        if group_name not in groups:
            continue
        
        values = groups[group_name][metric].dropna()
        
        if len(values) > 0:
            summary_records.append({
                'metric': metric,
                'group': group_name,
                'n': len(values),
                'mean': values.mean(),
                'std': values.std(),
                'median': values.median(),
                'p25': values.quantile(0.25),
                'p75': values.quantile(0.75),
            })

summary_df = pd.DataFrame(summary_records)

# Display pivot table
for metric in available_metrics[:8]:
    metric_data = summary_df[summary_df['metric'] == metric]
    if len(metric_data) > 0:
        print(f"\n{metric}:")
        pivot = metric_data.pivot(index='metric', columns='group', values='mean')
        print(pivot.round(4).to_string())

# %% [markdown]
# ### 5.2 统计检验：Incorrect Hall vs Correct

# %%
print("\n" + "="*70)
print("STATISTICAL TESTS: Incorrect (hall span) vs Correct (full span)")
print("="*70)
print("\nQuestion: Is the hall span of incorrect samples different from correct samples?")

test_results = []

for metric in available_metrics:
    correct_values = groups['correct_full'][metric].dropna().values
    hall_values = groups['incorrect_hall'][metric].dropna().values
    
    if len(correct_values) < 10 or len(hall_values) < 10:
        continue
    
    # Two-sample t-test
    t_stat, t_pvalue = stats.ttest_ind(correct_values, hall_values)
    
    # Mann-Whitney U (non-parametric)
    u_stat, u_pvalue = stats.mannwhitneyu(correct_values, hall_values, alternative='two-sided')
    
    # Effect size (Cohen's d)
    pooled_std = np.sqrt(
        ((len(correct_values)-1)*np.var(correct_values, ddof=1) + 
         (len(hall_values)-1)*np.var(hall_values, ddof=1)) /
        (len(correct_values) + len(hall_values) - 2)
    )
    cohen_d = (np.mean(correct_values) - np.mean(hall_values)) / (pooled_std + EPS)
    
    test_results.append({
        'metric': metric,
        'correct_mean': np.mean(correct_values),
        'hall_mean': np.mean(hall_values),
        'diff': np.mean(hall_values) - np.mean(correct_values),
        'cohen_d': cohen_d,
        't_pvalue': t_pvalue,
        'mw_pvalue': u_pvalue,
        'significant': u_pvalue < 0.05,
    })

test_df = pd.DataFrame(test_results)
test_df = test_df.sort_values('mw_pvalue')

print("\nResults (sorted by significance):")
print(test_df[['metric', 'correct_mean', 'hall_mean', 'diff', 'cohen_d', 'mw_pvalue', 'significant']].round(4).to_string(index=False))

# %% [markdown]
# ### 5.3 可视化：分布对比

# %%
def plot_metric_distributions(
    groups: Dict[str, pd.DataFrame],
    metrics: List[str],
    figsize=(16, 12),
):
    """Plot distribution comparisons for multiple metrics."""
    
    n_metrics = len(metrics)
    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()
    
    colors = {
        'correct_full': '#2ecc71',      # Green
        'incorrect_full': '#e74c3c',    # Red
        'incorrect_hall': '#9b59b6',    # Purple
        'incorrect_nonhall': '#3498db', # Blue
    }
    
    labels = {
        'correct_full': 'Correct (full)',
        'incorrect_full': 'Incorrect (full)',
        'incorrect_hall': 'Incorrect (hall)',
        'incorrect_nonhall': 'Incorrect (non-hall)',
    }
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        for group_name in ['correct_full', 'incorrect_hall', 'incorrect_nonhall']:
            if group_name not in groups:
                continue
            
            values = groups[group_name][metric].dropna()
            if len(values) > 0:
                ax.hist(values, bins=30, alpha=0.5, 
                       label=f"{labels[group_name]} (n={len(values)})",
                       color=colors[group_name], density=True)
                ax.axvline(values.mean(), color=colors[group_name], 
                          linestyle='--', linewidth=2)
        
        ax.set_xlabel(metric)
        ax.set_ylabel('Density')
        ax.set_title(metric)
        ax.legend(fontsize=8)
    
    # Hide empty axes
    for idx in range(len(metrics), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    return fig

# %%
# Plot key metrics
fig = plot_metric_distributions(groups, available_metrics[:9])
plt.suptitle('Trajectory Metric Distributions by Group', fontsize=14, y=1.02)
plt.savefig('metric_distributions.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 5.4 配对比较：同一 Incorrect 样本的 Hall vs Non-Hall

# %%
print("\n" + "="*70)
print("PAIRED COMPARISON: Hall vs Non-Hall (same samples)")
print("="*70)
print("\nWithin the same incorrect sample, is hall span more 'abnormal' than non-hall?")

# Find samples that have both hall and non_hall metrics
hall_df = groups['incorrect_hall'].set_index('sample_idx')
nonhall_df = groups['incorrect_nonhall'].set_index('sample_idx')
correct_df = groups['correct_full']

# Common samples
common_idx = hall_df.index.intersection(nonhall_df.index)
print(f"\nSamples with both hall and non-hall spans: {len(common_idx)}")

paired_results = []

for metric in available_metrics:
    # Get correct reference
    correct_mean = correct_df[metric].mean()
    correct_std = correct_df[metric].std()
    
    # Get paired values
    hall_values = hall_df.loc[common_idx, metric].values
    nonhall_values = nonhall_df.loc[common_idx, metric].values
    
    # Filter valid pairs
    valid = np.isfinite(hall_values) & np.isfinite(nonhall_values)
    if valid.sum() < 10:
        continue
    
    hall_valid = hall_values[valid]
    nonhall_valid = nonhall_values[valid]
    
    # Compute "abnormality" = |value - correct_mean| / correct_std
    hall_zscore = np.abs(hall_valid - correct_mean) / (correct_std + EPS)
    nonhall_zscore = np.abs(nonhall_valid - correct_mean) / (correct_std + EPS)
    
    # Paired comparison
    diff = hall_zscore - nonhall_zscore
    
    # Wilcoxon test
    try:
        w_stat, w_pvalue = stats.wilcoxon(hall_zscore, nonhall_zscore)
    except:
        w_pvalue = 1.0
    
    paired_results.append({
        'metric': metric,
        'n_pairs': valid.sum(),
        'hall_zscore_mean': hall_zscore.mean(),
        'nonhall_zscore_mean': nonhall_zscore.mean(),
        'diff_mean': diff.mean(),
        'hall_more_abnormal_pct': (diff > 0).mean() * 100,
        'wilcoxon_pvalue': w_pvalue,
    })

paired_df = pd.DataFrame(paired_results)
paired_df = paired_df.sort_values('hall_more_abnormal_pct', ascending=False)

print("\nResults (sorted by % hall more abnormal):")
print(paired_df.round(3).to_string(index=False))

# %% [markdown]
# ### 5.5 综合可视化

# %%
# Create summary visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# 1. Effect sizes (Cohen's d) for each metric
ax = axes[0, 0]
test_sorted = test_df.sort_values('cohen_d')
colors = ['#e74c3c' if d < 0 else '#2ecc71' for d in test_sorted['cohen_d']]
bars = ax.barh(test_sorted['metric'], test_sorted['cohen_d'], color=colors, alpha=0.7)
ax.axvline(0, color='black', linewidth=1)
ax.axvline(-0.5, color='gray', linestyle='--', alpha=0.5)
ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel("Cohen's d (Correct - Hall)")
ax.set_title("Effect Size: Correct vs Incorrect (hall span)")
ax.text(0.02, 0.98, "← Hall larger | Correct larger →", transform=ax.transAxes, 
        fontsize=9, va='top')

# 2. % hall more abnormal
ax = axes[0, 1]
paired_sorted = paired_df.sort_values('hall_more_abnormal_pct', ascending=True)
colors = ['#9b59b6' if p > 50 else '#3498db' for p in paired_sorted['hall_more_abnormal_pct']]
ax.barh(paired_sorted['metric'], paired_sorted['hall_more_abnormal_pct'], color=colors, alpha=0.7)
ax.axvline(50, color='red', linestyle='--', linewidth=2)
ax.set_xlabel('% samples where Hall is more abnormal')
ax.set_title('Paired Comparison: Hall vs Non-Hall')
ax.set_xlim(0, 100)

# 3. Box plots for top metrics
ax = axes[1, 0]
top_metrics = test_df.nsmallest(4, 'mw_pvalue')['metric'].tolist()

plot_data = []
for metric in top_metrics:
    for group in ['correct_full', 'incorrect_hall', 'incorrect_nonhall']:
        if group in groups:
            values = groups[group][metric].dropna()
            for v in values:
                plot_data.append({'metric': metric, 'group': group, 'value': v})

if plot_data:
    plot_df = pd.DataFrame(plot_data)
    
    # Simplify group names for plotting
    plot_df['group'] = plot_df['group'].map({
        'correct_full': 'Correct',
        'incorrect_hall': 'Inc (hall)',
        'incorrect_nonhall': 'Inc (non-hall)'
    })
    
    sns.boxplot(data=plot_df, x='metric', y='value', hue='group', ax=ax, palette=['#2ecc71', '#9b59b6', '#3498db'])
    ax.set_title('Distribution of Top Significant Metrics')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.legend(loc='upper right')

# 4. Summary table
ax = axes[1, 1]
ax.axis('off')

summary_text = "SUMMARY\n" + "="*50 + "\n\n"
summary_text += f"Samples:\n"
summary_text += f"  Correct: {len(groups['correct_full'])}\n"
summary_text += f"  Incorrect (with hall): {len(groups['incorrect_hall'])}\n\n"

# Most different metrics
summary_text += "Most Different Metrics (Hall vs Correct):\n"
for _, row in test_df.head(3).iterrows():
    summary_text += f"  {row['metric']}: Cohen's d = {row['cohen_d']:.2f}\n"

summary_text += "\nMetrics where Hall >> Non-Hall:\n"
high_hall = paired_df[paired_df['hall_more_abnormal_pct'] > 70]
for _, row in high_hall.head(3).iterrows():
    summary_text += f"  {row['metric']}: {row['hall_more_abnormal_pct']:.1f}% hall more abnormal\n"

summary_text += "\nMetrics where Non-Hall >> Hall:\n"
high_nonhall = paired_df[paired_df['hall_more_abnormal_pct'] < 30]
for _, row in high_nonhall.head(3).iterrows():
    summary_text += f"  {row['metric']}: {100-row['hall_more_abnormal_pct']:.1f}% non-hall more abnormal\n"

ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.savefig('metric_analysis_summary.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 6. 详细结论

# %%
print("\n" + "="*70)
print("DETAILED CONCLUSIONS")
print("="*70)

print("\n[1] Which metrics differ most between Correct and Incorrect (hall span)?")
print("-"*60)
sig_metrics = test_df[test_df['significant']]
print(f"  Significant metrics (p < 0.05): {len(sig_metrics)}/{len(test_df)}")
if len(sig_metrics) > 0:
    for _, row in sig_metrics.head(5).iterrows():
        direction = "Hall > Correct" if row['diff'] > 0 else "Hall < Correct"
        print(f"  {row['metric']:25s}: {direction}, Cohen's d = {row['cohen_d']:.3f}, p = {row['mw_pvalue']:.2e}")

print("\n[2] Within incorrect samples, is the signal in Hall or Non-Hall?")
print("-"*60)
for _, row in paired_df.iterrows():
    if row['hall_more_abnormal_pct'] > 70:
        location = "Signal in HALL"
    elif row['hall_more_abnormal_pct'] < 30:
        location = "Signal in NON-HALL"
    else:
        location = "Signal DISTRIBUTED"
    print(f"  {row['metric']:25s}: {row['hall_more_abnormal_pct']:5.1f}% hall more abnormal → {location}")

print("\n[3] Overall Interpretation")
print("-"*60)
mean_hall_pct = paired_df['hall_more_abnormal_pct'].mean()
print(f"  Average: {mean_hall_pct:.1f}% of samples have hall span more abnormal")

if mean_hall_pct > 60:
    print("  → Overall, error signal is primarily in HALLUCINATION regions")
elif mean_hall_pct < 40:
    print("  → Overall, error signal is primarily in NON-HALLUCINATION regions")
else:
    print("  → Error signal is DISTRIBUTED across regions (metric-dependent)")

# %%
# Save results
results_dir = Path(f"metric_distribution_{DATASET}_{MODEL}")
results_dir.mkdir(exist_ok=True)

all_metrics.to_csv(results_dir / "all_metrics_by_group.csv", index=False)
test_df.to_csv(results_dir / "correct_vs_hall_tests.csv", index=False)
paired_df.to_csv(results_dir / "hall_vs_nonhall_paired.csv", index=False)
summary_df.to_csv(results_dir / "summary_statistics.csv", index=False)

print(f"\nResults saved to {results_dir}/")

# %% [markdown]
# ## 7. 单个 Metric 深入分析

# %%
def analyze_single_metric(metric_name: str, groups: Dict, correct_df: pd.DataFrame):
    """Deep dive into a single metric."""
    
    print(f"\n{'='*60}")
    print(f"DEEP DIVE: {metric_name}")
    print(f"{'='*60}")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Get data
    correct_vals = groups['correct_full'][metric_name].dropna()
    hall_vals = groups['incorrect_hall'][metric_name].dropna()
    nonhall_vals = groups['incorrect_nonhall'][metric_name].dropna()
    
    # 1. Distribution comparison
    ax = axes[0]
    ax.hist(correct_vals, bins=30, alpha=0.5, label=f'Correct (n={len(correct_vals)})', 
            color='green', density=True)
    ax.hist(hall_vals, bins=30, alpha=0.5, label=f'Hall (n={len(hall_vals)})', 
            color='purple', density=True)
    ax.axvline(correct_vals.mean(), color='green', linestyle='--', linewidth=2)
    ax.axvline(hall_vals.mean(), color='purple', linestyle='--', linewidth=2)
    ax.set_xlabel(metric_name)
    ax.set_ylabel('Density')
    ax.set_title('Correct vs Incorrect (Hall span)')
    ax.legend()
    
    # 2. Box plot
    ax = axes[1]
    data_for_box = [correct_vals, hall_vals, nonhall_vals]
    labels = ['Correct', 'Hall', 'Non-Hall']
    bp = ax.boxplot(data_for_box, labels=labels, patch_artist=True)
    colors = ['#2ecc71', '#9b59b6', '#3498db']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel(metric_name)
    ax.set_title('Distribution by Group')
    
    # 3. Paired scatter (hall vs non-hall)
    ax = axes[2]
    hall_df = groups['incorrect_hall'].set_index('sample_idx')
    nonhall_df = groups['incorrect_nonhall'].set_index('sample_idx')
    common = hall_df.index.intersection(nonhall_df.index)
    
    if len(common) > 0:
        x = nonhall_df.loc[common, metric_name]
        y = hall_df.loc[common, metric_name]
        valid = np.isfinite(x) & np.isfinite(y)
        
        ax.scatter(x[valid], y[valid], alpha=0.5, s=30)
        lim = max(x[valid].max(), y[valid].max())
        ax.plot([0, lim], [0, lim], 'k--', alpha=0.5)
        ax.axhline(correct_vals.mean(), color='green', linestyle=':', alpha=0.7, label='Correct mean')
        ax.axvline(correct_vals.mean(), color='green', linestyle=':', alpha=0.7)
        
        pct_above = (y[valid] > x[valid]).mean() * 100
        ax.set_xlabel(f'{metric_name} (Non-Hall)')
        ax.set_ylabel(f'{metric_name} (Hall)')
        ax.set_title(f'Paired: Hall vs Non-Hall\n({pct_above:.1f}% above diagonal)')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(f'deepdive_{metric_name}.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Statistics
    print(f"\nStatistics:")
    print(f"  Correct mean: {correct_vals.mean():.4f} ± {correct_vals.std():.4f}")
    print(f"  Hall mean:    {hall_vals.mean():.4f} ± {hall_vals.std():.4f}")
    print(f"  Non-Hall mean:{nonhall_vals.mean():.4f} ± {nonhall_vals.std():.4f}")
    
    # Test
    _, p = stats.mannwhitneyu(correct_vals, hall_vals)
    print(f"\n  Correct vs Hall: p = {p:.2e}")

# %%
# Analyze a few key metrics
for metric in ['z_mag', 'efficiency', 'coe_c', 'state_angle_pi_mean']:
    if metric in available_metrics:
        analyze_single_metric(metric, groups, groups['correct_full'])

# %%
print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)

# %%
