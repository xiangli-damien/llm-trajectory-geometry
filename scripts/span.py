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
# # Signal Source Attribution: Where Does the Predictive Signal Come From?
#
# This notebook analyzes where the predictive signal for correctness detection comes from
# by systematically comparing different span regions across different sample categories.
#
# ## Key Questions:
# 1. What is the relationship between hallucination and incorrectness?
# 2. Where does the signal come from for different types of errors?
# 3. How do different span regions (answer, reasoning, hallucination) contribute to detection?

# %%
import sys
sys.path.insert(0, '..')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve
from scipy import stats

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

# %%
# Configuration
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

# Key metrics to analyze
KEY_METRICS = [
    'z_mag', 'z_ang', 'path_length',
    'coe_r', 'coe_c', 'efficiency',
    'mean_step_mag', 'mean_step_ang',
    'curvature_mean', 'lateral_ratio',
    'norm_drift_signed', 'ndr',
]

print(f"Configuration:")
print(f"  Run dir: {RUN_DIR}")
print(f"  Model: {MODEL}")
print(f"  Dataset: {DATASET}")
print(f"  Language: {LANGUAGE}")

# %% [markdown]
# ## 1. Load Data and Parse Spans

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

# Get data
token_store = store.get_token_store()
token_lengths = store.token_lengths
row_indices = store.row_indices
labels = store.labels
analysis_df = store.analysis_df

# %%
# Parse spans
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

all_answer_spans, all_hall_spans = parse_all_spans(
    analysis_df,
    inclusive_end=INCLUSIVE_END,
    answer_col=ANSWER_COL,
    hall_col=HALL_COL,
)

# %% [markdown]
# ## 2. Analyze Sample Categories

# %%
# Create masks
has_hall_mask = np.array([s is not None for s in all_hall_spans])
has_answer_mask = np.array([s is not None for s in all_answer_spans])
is_correct_mask = labels == 1
is_incorrect_mask = labels == 0

# Define sample categories
@dataclass
class SampleCategory:
    name: str
    description: str
    mask: np.ndarray
    indices: np.ndarray
    
    def __post_init__(self):
        self.count = self.mask.sum()

categories = {
    'all_correct': SampleCategory(
        'All Correct',
        'All correct samples',
        is_correct_mask,
        np.where(is_correct_mask)[0]
    ),
    'incorrect_with_hall': SampleCategory(
        'Incorrect w/ Hall',
        'Incorrect samples that have hallucination',
        is_incorrect_mask & has_hall_mask,
        np.where(is_incorrect_mask & has_hall_mask)[0]
    ),
    'incorrect_no_hall': SampleCategory(
        'Incorrect w/o Hall',
        'Incorrect samples without hallucination',
        is_incorrect_mask & ~has_hall_mask,
        np.where(is_incorrect_mask & ~has_hall_mask)[0]
    ),
    'correct_with_hall': SampleCategory(
        'Correct w/ Hall',
        'Correct samples that have hallucination (if any)',
        is_correct_mask & has_hall_mask,
        np.where(is_correct_mask & has_hall_mask)[0]
    ),
}

# Print category statistics
print("Sample Category Analysis:")
print("=" * 60)
total_samples = len(labels)
for cat_name, cat in categories.items():
    pct = cat.count / total_samples * 100
    print(f"{cat.description:35s}: {cat.count:4d} ({pct:5.1f}%)")

# Analyze hallucination-error relationship
print(f"\nHallucination-Error Relationship:")
print("-" * 60)
print(f"Total samples with hallucination: {has_hall_mask.sum()}")
print(f"  - Incorrect: {categories['incorrect_with_hall'].count} ({categories['incorrect_with_hall'].count/has_hall_mask.sum()*100:.1f}%)")
print(f"  - Correct: {categories['correct_with_hall'].count} ({categories['correct_with_hall'].count/has_hall_mask.sum()*100:.1f}%)")
print(f"\nTotal incorrect samples: {is_incorrect_mask.sum()}")
print(f"  - With hallucination: {categories['incorrect_with_hall'].count} ({categories['incorrect_with_hall'].count/is_incorrect_mask.sum()*100:.1f}%)")
print(f"  - Without hallucination: {categories['incorrect_no_hall'].count} ({categories['incorrect_no_hall'].count/is_incorrect_mask.sum()*100:.1f}%)")

# %% [markdown]
# ## 3. Compute Hidden States for Different Span Variants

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

# Define variants to compute
VARIANTS = [
    "full",           # Full response
    "hall",           # Hallucination regions only
    "non_hall",       # Non-hallucination regions
    "answer",         # Answer region only
    "before_answer",  # Reasoning region (before answer)
    "outside_answer", # Everything except answer
]

# Compute states for each variant
variant_data: Dict[str, VariantData] = {}

print("\nComputing hidden states for each variant...")
for variant_name in VARIANTS:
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
    print(f"  {variant_name:15s}: {vd.valid_mask.sum()} valid samples, avg {vd.token_counts[vd.valid_mask].mean():.1f} tokens")

# %% [markdown]
# ## 4. Compute Trajectory Metrics

# %%
def compute_metrics_for_variant(
    variant_data: VariantData,
    eps: float = 1e-12,
    disp_min: float = 1e-6,
    ang_min: float = 1e-3,
) -> Tuple[Dict[str, np.ndarray], Dict[str, MetricDirection]]:
    """Compute trajectory metrics for a variant's hidden states."""
    
    # Filter to valid samples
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

# Compute metrics for each variant
variant_metrics: Dict[str, Dict[str, np.ndarray]] = {}
metric_directions: Dict[str, MetricDirection] = {}

print("\nComputing trajectory metrics for each variant...")
for variant_name, vd in variant_data.items():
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

print(f"Computed {len(metric_directions)} metrics")

# %% [markdown]
# ## 5. Distribution Analysis: Where Does the Signal Come From?

# %%
def plot_distributions_by_category(
    variant_metrics: Dict[str, Dict[str, np.ndarray]],
    categories: Dict[str, SampleCategory],
    metric_name: str,
    variants_to_plot: List[str],
    figsize: Tuple[float, float] = (16, 10),
):
    """
    Plot distributions of a metric across different span variants,
    separated by sample categories.
    """
    n_variants = len(variants_to_plot)
    n_categories = len(categories)
    
    fig, axes = plt.subplots(
        n_categories, n_variants,
        figsize=figsize,
        sharex='col',
        sharey='row'
    )
    
    if n_categories == 1:
        axes = axes.reshape(1, -1)
    if n_variants == 1:
        axes = axes.reshape(-1, 1)
    
    # Color scheme
    colors = {
        'all_correct': 'green',
        'incorrect_with_hall': 'red',
        'incorrect_no_hall': 'orange',
        'correct_with_hall': 'blue',
    }
    
    # Plot each category x variant
    for i, (cat_name, category) in enumerate(categories.items()):
        for j, variant_name in enumerate(variants_to_plot):
            ax = axes[i, j]
            
            if variant_name not in variant_metrics:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center')
                continue
            
            if metric_name not in variant_metrics[variant_name]:
                ax.text(0.5, 0.5, 'Metric not found', ha='center', va='center')
                continue
            
            # Get scores for this category
            scores = variant_metrics[variant_name][metric_name]
            cat_scores = scores[category.mask]
            valid_scores = cat_scores[np.isfinite(cat_scores)]
            
            if len(valid_scores) < 5:
                ax.text(0.5, 0.5, f'n={len(valid_scores)}', ha='center', va='center')
                continue
            
            # Plot distribution
            ax.hist(valid_scores, bins=30, alpha=0.7, 
                   color=colors.get(cat_name, 'gray'),
                   edgecolor='black', linewidth=0.5)
            
            # Add statistics
            mean_val = np.mean(valid_scores)
            median_val = np.median(valid_scores)
            ax.axvline(mean_val, color='black', linestyle='--', alpha=0.8, label='Mean')
            ax.axvline(median_val, color='black', linestyle=':', alpha=0.8, label='Median')
            
            # Labels
            if i == 0:
                ax.set_title(f'{variant_name}', fontsize=12)
            if j == 0:
                ax.set_ylabel(f'{category.name}\n(n={len(valid_scores)})', fontsize=10)
            if i == n_categories - 1:
                ax.set_xlabel(metric_name, fontsize=10)
            
            # Add stats text
            ax.text(0.98, 0.95, f'μ={mean_val:.3f}\nm={median_val:.3f}',
                   transform=ax.transAxes, ha='right', va='top',
                   fontsize=8, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.suptitle(f'Distribution Analysis: {metric_name}', fontsize=14)
    plt.tight_layout()
    return fig

# %%
# Plot distributions for key metrics
for metric in KEY_METRICS[:3]:  # First 3 metrics
    print(f"\nAnalyzing metric: {metric}")
    
    fig = plot_distributions_by_category(
        variant_metrics,
        categories,
        metric,
        variants_to_plot=['full', 'answer', 'before_answer'],
        figsize=(12, 10)
    )
    plt.savefig(f'dist_analysis_{metric}_basic.png', dpi=150, bbox_inches='tight')
    plt.show()

# %% [markdown]
# ## 6. Hallucination-Specific Analysis

# %%
def plot_hallucination_analysis(
    variant_metrics: Dict[str, Dict[str, np.ndarray]],
    categories: Dict[str, SampleCategory],
    metric_name: str,
    figsize: Tuple[float, float] = (14, 8),
):
    """
    Special plot for hallucination analysis:
    Compare hall vs non_hall spans for samples that have hallucination.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Focus on incorrect samples with hallucination
    cat = categories['incorrect_with_hall']
    correct_cat = categories['all_correct']
    
    # 1. Hall span distribution (incorrect w/ hall vs correct)
    ax1 = axes[0, 0]
    if 'hall' in variant_metrics and metric_name in variant_metrics['hall']:
        hall_scores = variant_metrics['hall'][metric_name]
        
        # Incorrect samples, hall span
        incorrect_hall = hall_scores[cat.mask]
        incorrect_hall = incorrect_hall[np.isfinite(incorrect_hall)]
        
        # For comparison: full span from correct samples
        full_scores = variant_metrics['full'][metric_name]
        correct_full = full_scores[correct_cat.mask]
        correct_full = correct_full[np.isfinite(correct_full)]
        
        ax1.hist(incorrect_hall, bins=30, alpha=0.6, color='red', 
                label=f'Incorrect (hall span) n={len(incorrect_hall)}', density=True)
        ax1.hist(correct_full, bins=30, alpha=0.6, color='green',
                label=f'Correct (full) n={len(correct_full)}', density=True)
        ax1.set_title('Hallucination Span Signal')
        ax1.set_xlabel(metric_name)
        ax1.set_ylabel('Density')
        ax1.legend()
    
    # 2. Non-hall span distribution (same incorrect samples)
    ax2 = axes[0, 1]
    if 'non_hall' in variant_metrics and metric_name in variant_metrics['non_hall']:
        nonhall_scores = variant_metrics['non_hall'][metric_name]
        
        # Incorrect samples, non-hall span
        incorrect_nonhall = nonhall_scores[cat.mask]
        incorrect_nonhall = incorrect_nonhall[np.isfinite(incorrect_nonhall)]
        
        ax2.hist(incorrect_nonhall, bins=30, alpha=0.6, color='orange',
                label=f'Incorrect (non-hall span) n={len(incorrect_nonhall)}', density=True)
        ax2.hist(correct_full, bins=30, alpha=0.6, color='green',
                label=f'Correct (full) n={len(correct_full)}', density=True)
        ax2.set_title('Non-Hallucination Span Signal')
        ax2.set_xlabel(metric_name)
        ax2.set_ylabel('Density')
        ax2.legend()
    
    # 3. Direct comparison: hall vs non_hall (same samples)
    ax3 = axes[1, 0]
    if all(v in variant_metrics for v in ['hall', 'non_hall']):
        hall_scores = variant_metrics['hall'][metric_name]
        nonhall_scores = variant_metrics['non_hall'][metric_name]
        
        # Get paired data (same samples)
        paired_mask = cat.mask & np.isfinite(hall_scores) & np.isfinite(nonhall_scores)
        paired_hall = hall_scores[paired_mask]
        paired_nonhall = nonhall_scores[paired_mask]
        
        # Scatter plot
        ax3.scatter(paired_hall, paired_nonhall, alpha=0.6, s=30)
        ax3.plot([paired_hall.min(), paired_hall.max()], 
                [paired_hall.min(), paired_hall.max()], 
                'k--', alpha=0.5, label='y=x')
        ax3.set_xlabel(f'{metric_name} (hall span)')
        ax3.set_ylabel(f'{metric_name} (non-hall span)')
        ax3.set_title(f'Paired Comparison (n={len(paired_hall)})')
        
        # Add correlation
        if len(paired_hall) > 10:
            corr = np.corrcoef(paired_hall, paired_nonhall)[0, 1]
            ax3.text(0.05, 0.95, f'Corr: {corr:.3f}', 
                    transform=ax3.transAxes, 
                    bbox=dict(boxstyle='round', facecolor='white'))
    
    # 4. Statistical summary
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    summary_text = f"Metric: {metric_name}\n\n"
    
    # Compute statistics
    if all(v in variant_metrics for v in ['hall', 'non_hall', 'full']):
        for variant in ['hall', 'non_hall', 'full']:
            scores = variant_metrics[variant][metric_name]
            
            # Incorrect with hall
            inc_scores = scores[cat.mask]
            inc_scores = inc_scores[np.isfinite(inc_scores)]
            
            # Correct
            cor_scores = scores[correct_cat.mask]
            cor_scores = cor_scores[np.isfinite(cor_scores)]
            
            if len(inc_scores) > 10 and len(cor_scores) > 10:
                # T-test
                t_stat, p_val = stats.ttest_ind(inc_scores, cor_scores)
                effect_size = (np.mean(inc_scores) - np.mean(cor_scores)) / np.sqrt(
                    (np.var(inc_scores) + np.var(cor_scores)) / 2
                )
                
                summary_text += f"\n{variant} span:\n"
                summary_text += f"  Incorrect μ={np.mean(inc_scores):.3f}\n"
                summary_text += f"  Correct μ={np.mean(cor_scores):.3f}\n"
                summary_text += f"  Δμ={np.mean(inc_scores) - np.mean(cor_scores):.3f}\n"
                summary_text += f"  Effect size={effect_size:.3f}\n"
                summary_text += f"  p-value={p_val:.3e}\n"
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, 
            fontsize=10, va='top', family='monospace')
    
    plt.suptitle(f'Hallucination Analysis: {metric_name}', fontsize=14)
    plt.tight_layout()
    return fig

# %%
# Analyze key metrics for hallucination
for metric in KEY_METRICS[:3]:
    print(f"\nHallucination analysis for: {metric}")
    
    fig = plot_hallucination_analysis(
        variant_metrics,
        categories,
        metric,
        figsize=(14, 10)
    )
    plt.savefig(f'hall_analysis_{metric}.png', dpi=150, bbox_inches='tight')
    plt.show()

# %% [markdown]
# ## 7. Answer vs Reasoning Analysis

# %%
def plot_answer_reasoning_analysis(
    variant_metrics: Dict[str, Dict[str, np.ndarray]],
    labels: np.ndarray,
    metric_name: str,
    figsize: Tuple[float, float] = (14, 8),
):
    """
    Compare answer span vs reasoning span (before_answer) for correct and incorrect samples.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    is_correct = labels == 1
    is_incorrect = labels == 0
    
    # 1. Answer span: correct vs incorrect
    ax1 = axes[0, 0]
    if 'answer' in variant_metrics and metric_name in variant_metrics['answer']:
        answer_scores = variant_metrics['answer'][metric_name]
        
        correct_answer = answer_scores[is_correct & np.isfinite(answer_scores)]
        incorrect_answer = answer_scores[is_incorrect & np.isfinite(answer_scores)]
        
        ax1.hist(correct_answer, bins=30, alpha=0.6, color='green',
                label=f'Correct (n={len(correct_answer)})', density=True)
        ax1.hist(incorrect_answer, bins=30, alpha=0.6, color='red',
                label=f'Incorrect (n={len(incorrect_answer)})', density=True)
        ax1.set_title('Answer Span Distribution')
        ax1.set_xlabel(metric_name)
        ax1.set_ylabel('Density')
        ax1.legend()
        
        # Add separation metric
        if len(correct_answer) > 10 and len(incorrect_answer) > 10:
            auroc = roc_auc_score(
                np.concatenate([np.ones(len(correct_answer)), np.zeros(len(incorrect_answer))]),
                np.concatenate([correct_answer, incorrect_answer])
            )
            ax1.text(0.05, 0.95, f'AUROC: {auroc:.3f}', 
                    transform=ax1.transAxes,
                    bbox=dict(boxstyle='round', facecolor='white'))
    
    # 2. Reasoning span: correct vs incorrect
    ax2 = axes[0, 1]
    if 'before_answer' in variant_metrics and metric_name in variant_metrics['before_answer']:
        reasoning_scores = variant_metrics['before_answer'][metric_name]
        
        correct_reasoning = reasoning_scores[is_correct & np.isfinite(reasoning_scores)]
        incorrect_reasoning = reasoning_scores[is_incorrect & np.isfinite(reasoning_scores)]
        
        ax2.hist(correct_reasoning, bins=30, alpha=0.6, color='green',
                label=f'Correct (n={len(correct_reasoning)})', density=True)
        ax2.hist(incorrect_reasoning, bins=30, alpha=0.6, color='red',
                label=f'Incorrect (n={len(incorrect_reasoning)})', density=True)
        ax2.set_title('Reasoning Span Distribution')
        ax2.set_xlabel(metric_name)
        ax2.set_ylabel('Density')
        ax2.legend()
        
        # Add separation metric
        if len(correct_reasoning) > 10 and len(incorrect_reasoning) > 10:
            auroc = roc_auc_score(
                np.concatenate([np.ones(len(correct_reasoning)), np.zeros(len(incorrect_reasoning))]),
                np.concatenate([correct_reasoning, incorrect_reasoning])
            )
            ax2.text(0.05, 0.95, f'AUROC: {auroc:.3f}',
                    transform=ax2.transAxes,
                    bbox=dict(boxstyle='round', facecolor='white'))
    
    # 3. Paired comparison: answer vs reasoning (incorrect samples)
    ax3 = axes[1, 0]
    if all(v in variant_metrics for v in ['answer', 'before_answer']):
        answer_scores = variant_metrics['answer'][metric_name]
        reasoning_scores = variant_metrics['before_answer'][metric_name]
        
        # Get paired data for incorrect samples
        paired_mask = is_incorrect & np.isfinite(answer_scores) & np.isfinite(reasoning_scores)
        paired_answer = answer_scores[paired_mask]
        paired_reasoning = reasoning_scores[paired_mask]
        
        if len(paired_answer) > 10:
            ax3.scatter(paired_answer, paired_reasoning, alpha=0.6, s=30, color='red')
            ax3.plot([paired_answer.min(), paired_answer.max()],
                    [paired_answer.min(), paired_answer.max()],
                    'k--', alpha=0.5, label='y=x')
            ax3.set_xlabel(f'{metric_name} (answer span)')
            ax3.set_ylabel(f'{metric_name} (reasoning span)')
            ax3.set_title(f'Incorrect Samples: Answer vs Reasoning (n={len(paired_answer)})')
            
            # Add correlation
            corr = np.corrcoef(paired_answer, paired_reasoning)[0, 1]
            ax3.text(0.05, 0.95, f'Corr: {corr:.3f}',
                    transform=ax3.transAxes,
                    bbox=dict(boxstyle='round', facecolor='white'))
    
    # 4. Statistical comparison
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    summary_text = f"Statistical Comparison: {metric_name}\n" + "="*40 + "\n\n"
    
    # Compare effect sizes
    if all(v in variant_metrics for v in ['answer', 'before_answer', 'full']):
        results = []
        for variant in ['answer', 'before_answer', 'full']:
            scores = variant_metrics[variant][metric_name]
            
            cor_scores = scores[is_correct & np.isfinite(scores)]
            inc_scores = scores[is_incorrect & np.isfinite(scores)]
            
            if len(cor_scores) > 10 and len(inc_scores) > 10:
                # Effect size (Cohen's d)
                effect_size = (np.mean(inc_scores) - np.mean(cor_scores)) / np.sqrt(
                    (np.var(inc_scores) + np.var(cor_scores)) / 2
                )
                
                # AUROC
                y_true = np.concatenate([np.ones(len(cor_scores)), np.zeros(len(inc_scores))])
                y_score = np.concatenate([cor_scores, inc_scores])
                auroc = roc_auc_score(y_true, y_score)
                
                results.append({
                    'variant': variant,
                    'effect_size': effect_size,
                    'auroc': auroc,
                    'n_correct': len(cor_scores),
                    'n_incorrect': len(inc_scores),
                })
        
        # Sort by AUROC
        results.sort(key=lambda x: x['auroc'], reverse=True)
        
        for res in results:
            summary_text += f"{res['variant']:15s}: "
            summary_text += f"AUROC={res['auroc']:.3f}, "
            summary_text += f"d={res['effect_size']:.3f}\n"
            summary_text += f"{'':17s}(n_cor={res['n_correct']}, n_inc={res['n_incorrect']})\n\n"
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes,
            fontsize=10, va='top', family='monospace')
    
    plt.suptitle(f'Answer vs Reasoning Analysis', fontsize=14)
    plt.tight_layout()
    return fig

# %%
# Analyze answer vs reasoning for key metrics
for metric in KEY_METRICS[:3]:
    print(f"\nAnswer vs Reasoning analysis for: {metric}")
    
    fig = plot_answer_reasoning_analysis(
        variant_metrics,
        labels,
        metric,
        figsize=(14, 10)
    )
    plt.savefig(f'answer_reasoning_analysis_{metric}.png', dpi=150, bbox_inches='tight')
    plt.show()

# %% [markdown]
# ## 8. Comprehensive Attribution Summary

# %%
def compute_comprehensive_attribution(
    variant_metrics: Dict[str, Dict[str, np.ndarray]],
    metric_directions: Dict[str, MetricDirection],
    labels: np.ndarray,
    categories: Dict[str, SampleCategory],
    metrics_to_analyze: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute comprehensive attribution analysis across all variants and categories.
    """
    if metrics_to_analyze is None:
        metrics_to_analyze = list(metric_directions.keys())
    
    results = []
    
    for metric_name in metrics_to_analyze:
        direction = metric_directions.get(metric_name, MetricDirection.HIGHER_BETTER)
        
        for variant_name, metrics in variant_metrics.items():
            if metric_name not in metrics:
                continue
            
            scores = metrics[metric_name]
            
            # Overall performance
            valid_mask = np.isfinite(scores)
            if valid_mask.sum() > 20:
                y_true = labels[valid_mask]
                y_score = scores[valid_mask]
                
                if direction == MetricDirection.LOWER_BETTER:
                    y_score = -y_score
                
                if len(np.unique(y_true)) == 2:
                    overall_auroc = roc_auc_score(y_true, y_score)
                    
                    # Per-category performance
                    cat_aurocs = {}
                    for cat_name, cat in categories.items():
                        cat_valid = cat.mask & valid_mask
                        if cat_valid.sum() > 10:
                            cat_labels = labels[cat_valid]
                            cat_scores = scores[cat_valid]
                            if direction == MetricDirection.LOWER_BETTER:
                                cat_scores = -cat_scores
                            
                            if len(np.unique(cat_labels)) == 2:
                                cat_aurocs[cat_name] = roc_auc_score(cat_labels, cat_scores)
                    
                    results.append({
                        'metric': metric_name,
                        'variant': variant_name,
                        'overall_auroc': overall_auroc,
                        'n_valid': valid_mask.sum(),
                        **cat_aurocs
                    })
    
    return pd.DataFrame(results)

# %%
# Compute comprehensive attribution
attribution_df = compute_comprehensive_attribution(
    variant_metrics,
    metric_directions,
    labels,
    categories,
    metrics_to_analyze=KEY_METRICS,
)

# Create summary table
if len(attribution_df) > 0:
    # Pivot for better visualization
    summary_pivot = attribution_df.pivot_table(
        index='metric',
        columns='variant',
        values='overall_auroc',
        aggfunc='mean'
    )
    
    print("\nComprehensive Attribution Summary (AUROC)")
    print("=" * 80)
    print(summary_pivot.round(3).to_string())
    
    # Find best variant for each metric
    print("\n\nBest Variant for Each Metric:")
    print("-" * 40)
    for metric in summary_pivot.index:
        best_variant = summary_pivot.loc[metric].idxmax()
        best_auroc = summary_pivot.loc[metric].max()
        print(f"{metric:25s}: {best_variant:15s} (AUROC={best_auroc:.3f})")

# %% [markdown]
# ## 9. Key Insights Visualization

# %%
def create_insights_visualization(
    attribution_df: pd.DataFrame,
    categories: Dict[str, SampleCategory],
    has_hall_mask: np.ndarray,
    labels: np.ndarray,
):
    """Create a comprehensive visualization of key insights."""
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Sample composition pie chart
    ax1 = fig.add_subplot(gs[0, 0])
    cat_counts = [cat.count for cat in categories.values()]
    cat_labels = [f"{cat.name}\n({cat.count})" for cat in categories.values()]
    colors_pie = ['green', 'red', 'orange', 'blue']
    ax1.pie(cat_counts, labels=cat_labels, colors=colors_pie[:len(cat_counts)],
            autopct='%1.1f%%', startangle=90)
    ax1.set_title('Sample Composition')
    
    # 2. Variant performance heatmap
    ax2 = fig.add_subplot(gs[0, 1:])
    if len(attribution_df) > 0:
        pivot = attribution_df.pivot_table(
            index='metric',
            columns='variant',
            values='overall_auroc'
        )
        
        sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlBu_r',
                   center=0.5, vmin=0.3, vmax=0.9, ax=ax2,
                   cbar_kws={'label': 'AUROC'})
        ax2.set_title('Variant Performance Across Metrics')
    
    # 3. Hallucination-Error relationship
    ax3 = fig.add_subplot(gs[1, 0])
    data = {
        'Has Hallucination': [
            categories['incorrect_with_hall'].count,
            categories['correct_with_hall'].count
        ],
        'No Hallucination': [
            categories['incorrect_no_hall'].count,
            len(labels) - has_hall_mask.sum() - categories['incorrect_no_hall'].count
        ]
    }
    df_bar = pd.DataFrame(data, index=['Incorrect', 'Correct'])
    df_bar.plot(kind='bar', ax=ax3, color=['red', 'green'])
    ax3.set_title('Hallucination vs Correctness')
    ax3.set_ylabel('Count')
    ax3.legend(title='', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 4. Best performing variants
    ax4 = fig.add_subplot(gs[1, 1:])
    if len(attribution_df) > 0:
        # Count how often each variant is best
        best_counts = {}
        for metric in pivot.index:
            best_variant = pivot.loc[metric].idxmax()
            best_counts[best_variant] = best_counts.get(best_variant, 0) + 1
        
        variants = list(best_counts.keys())
        counts = [best_counts[v] for v in variants]
        
        ax4.bar(variants, counts, color='steelblue', edgecolor='black')
        ax4.set_title('How Often Each Variant Performs Best')
        ax4.set_xlabel('Variant')
        ax4.set_ylabel('Number of Metrics')
        ax4.set_xticklabels(variants, rotation=45, ha='right')
    
    # 5. Key insights text
    ax5 = fig.add_subplot(gs[2, :])
    ax5.axis('off')
    
    insights_text = "KEY INSIGHTS\n" + "="*60 + "\n\n"
    
    # Insight 1: Hallucination-Error relationship
    total_incorrect = categories['incorrect_with_hall'].count + categories['incorrect_no_hall'].count
    hall_pct = categories['incorrect_with_hall'].count / total_incorrect * 100
    insights_text += f"1. HALLUCINATION-ERROR RELATIONSHIP:\n"
    insights_text += f"   • {hall_pct:.1f}% of incorrect samples have hallucination\n"
    insights_text += f"   • {100-hall_pct:.1f}% of incorrect samples have NO hallucination\n\n"
    
    # Insight 2: Signal source
    if len(attribution_df) > 0:
        # Average performance by variant
        avg_perf = attribution_df.groupby('variant')['overall_auroc'].mean().sort_values(ascending=False)
        insights_text += f"2. SIGNAL SOURCE (Average AUROC across metrics):\n"
        for i, (variant, auroc) in enumerate(avg_perf.head(3).items()):
            insights_text += f"   {i+1}. {variant}: {auroc:.3f}\n"
        insights_text += "\n"
        
        # Specific comparisons
        if 'hall' in avg_perf and 'non_hall' in avg_perf:
            hall_vs_nonhall = avg_perf['hall'] - avg_perf['non_hall']
            insights_text += f"3. HALLUCINATION ATTRIBUTION:\n"
            insights_text += f"   • Hall span AUROC advantage: {hall_vs_nonhall:+.3f}\n"
            if hall_vs_nonhall > 0.02:
                insights_text += f"   → Signal primarily from hallucination regions\n"
            else:
                insights_text += f"   → Signal distributed across regions\n"
    
    ax5.text(0.05, 0.95, insights_text, transform=ax5.transAxes,
            fontsize=11, va='top', family='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))
    
    plt.suptitle('Signal Source Attribution: Comprehensive Analysis', fontsize=16)
    return fig

# %%
# Create insights visualization
has_hall_mask = np.array([s is not None for s in all_hall_spans])

fig = create_insights_visualization(
    attribution_df,
    categories,
    has_hall_mask,
    labels,
)
plt.savefig('comprehensive_insights.png', dpi=200, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 10. Export Results

# %%
# Create results directory
results_dir = Path(f"signal_attribution_results_{DATASET}_{MODEL}")
results_dir.mkdir(exist_ok=True)

# Save attribution data
if len(attribution_df) > 0:
    attribution_df.to_csv(results_dir / "attribution_analysis.csv", index=False)
    
    # Save pivot tables
    for value_col in ['overall_auroc']:
        if value_col in attribution_df.columns:
            pivot = attribution_df.pivot_table(
                index='metric',
                columns='variant',
                values=value_col
            )
            pivot.to_csv(results_dir / f"attribution_pivot_{value_col}.csv")

# Save category statistics
cat_stats = []
for cat_name, cat in categories.items():
    cat_stats.append({
        'category': cat_name,
        'description': cat.description,
        'count': cat.count,
        'percentage': cat.count / len(labels) * 100
    })
cat_stats_df = pd.DataFrame(cat_stats)
cat_stats_df.to_csv(results_dir / "category_statistics.csv", index=False)

# Save summary report
with open(results_dir / "summary_report.txt", 'w') as f:
    f.write("SIGNAL SOURCE ATTRIBUTION ANALYSIS\n")
    f.write("="*60 + "\n\n")
    
    f.write(f"Dataset: {DATASET}\n")
    f.write(f"Model: {MODEL}\n")
    f.write(f"Total samples: {len(labels)}\n")
    f.write(f"Accuracy: {(labels == 1).mean():.2%}\n\n")
    
    f.write("SAMPLE CATEGORIES:\n")
    f.write("-"*40 + "\n")
    for _, row in cat_stats_df.iterrows():
        f.write(f"{row['description']:35s}: {row['count']:4d} ({row['percentage']:5.1f}%)\n")
    
    f.write("\n\nKEY FINDINGS:\n")
    f.write("-"*40 + "\n")
    
    # Hallucination-Error relationship
    total_incorrect = categories['incorrect_with_hall'].count + categories['incorrect_no_hall'].count
    if total_incorrect > 0:
        hall_pct = categories['incorrect_with_hall'].count / total_incorrect * 100
        f.write(f"1. {hall_pct:.1f}% of incorrect samples have hallucination\n")
        f.write(f"2. {100-hall_pct:.1f}% of incorrect samples have NO hallucination\n\n")
    
    # Best performing variants
    if len(attribution_df) > 0:
        avg_perf = attribution_df.groupby('variant')['overall_auroc'].mean().sort_values(ascending=False)
        f.write("3. Average AUROC by variant:\n")
        for variant, auroc in avg_perf.items():
            f.write(f"   {variant:15s}: {auroc:.3f}\n")

print(f"\nResults saved to: {results_dir}/")
print("Files created:")
for file in sorted(results_dir.glob("*")):
    print(f"  - {file.name}")

# %%
print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)