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
# # Signal Localization: Where Does the Error Signal Come From?
# 
# ## 核心问题
# 
# 我们想知道：在 incorrect 样本中，错误信号集中在哪个区域？
# - Hallucination span?
# - Non-hallucination span?
# - Answer span?
# - Reasoning (before answer) span?
# 
# ## 为什么不用 AUROC？
# 
# AUROC 需要做分类任务（区分 correct vs incorrect），但：
# 1. 有 hallucination 的样本几乎都是 incorrect（标签不平衡）
# 2. 不同 variant 的有效样本集不同（无法公平比较）
# 
# ## 本实验的设计思路
# 
# **核心思想**：不做分类，而是测量"异常程度"
# 
# 1. 用 **correct 样本**建立"正常"参照分布
# 2. 对 **incorrect 样本**的各区域，计算相对于参照的"异常分数"
# 3. 在**同一样本内**配对比较不同区域的异常程度
# 4. 用**配对统计检验**确定哪个区域更异常
# 
# 这样设计的优点：
# - 不需要在 incorrect 样本内做分类
# - 配对比较消除样本间差异
# - 直接回答"信号来自哪里"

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
from scipy import stats
from scipy.spatial.distance import mahalanobis
import warnings
warnings.filterwarnings('ignore')

from ltg.analysis.io import RunStore
from ltg.analysis.types import FilterSpec, MetricDirection
from ltg.analysis.states.token_store import TokenStore
from ltg.analysis.spans.types import SpanSet, TokenSpan
from ltg.analysis.spans.parse import parse_span, parse_span_list
from ltg.analysis.spans.variants import SpanVariantSpec, build_variant_spanset
from ltg.analysis.states.aggregate import aggregate_mean_over_spanset
from ltg.analysis.metrics.axis1_cache import compute_cache
from ltg.analysis.metrics.axis1_metrics import scalar_metrics_from_cache

# %% [markdown]
# ## 1. Configuration and Data Loading

# %%
# Configuration
RUN_DIR = "../storage/runs/run_20251217_064837_m1_d7"
MODEL = "Qwen2-7B-Instruct"
DATASET = "gsm8k"  # or "belebele"
LANGUAGE = "en"

# Span config
INCLUSIVE_END = False
ANSWER_COL = "answer_span_tok"
HALL_COL = "hallucination_spans_tok"

# Numerical stability
EPS = 1e-12

print(f"Dataset: {DATASET}, Model: {MODEL}")

# %%
# Load data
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
        # Answer span
        answer_raw = row.get(answer_col)
        answer_span = None
        if answer_raw is not None and pd.notna(answer_raw):
            parsed = parse_span(answer_raw, inclusive_end)
            if parsed is not None:
                answer_span = SpanSet([parsed])
        all_answer_spans.append(answer_span)
        
        # Hall spans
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
has_answer_mask = np.array([s is not None for s in all_answer_spans])

print(f"\nSpan statistics:")
print(f"  Has hallucination: {has_hall_mask.sum()}")
print(f"  Has answer span: {has_answer_mask.sum()}")

# Check label distribution
print(f"\nLabel distribution in hall subset:")
hall_labels = labels[has_hall_mask]
print(f"  Correct: {(hall_labels==1).sum()}, Incorrect: {(hall_labels==0).sum()}")

# %% [markdown]
# ## 3. Compute Hidden States for Each Variant
# 
# 我们需要为每个样本计算多个区域的隐藏状态。

# %%
def compute_sample_variant_states(
    token_store: TokenStore,
    row_idx: int,
    token_len: int,
    answer_span: Optional[SpanSet],
    hall_spans: Optional[SpanSet],
    variants: List[str],
) -> Dict[str, Optional[np.ndarray]]:
    """Compute hidden state mean for multiple variants of a single sample."""
    results = {}
    
    for variant_name in variants:
        variant_spec = SpanVariantSpec(variant_name, variant_name)
        spanset = build_variant_spanset(variant_spec, token_len, answer_span, hall_spans)
        
        if spanset.is_empty():
            results[variant_name] = None
            continue
        
        mean_state, count = aggregate_mean_over_spanset(token_store, row_idx, spanset)
        
        if count > 0 and not np.any(np.isnan(mean_state)):
            results[variant_name] = mean_state  # (n_layers, hidden_dim)
        else:
            results[variant_name] = None
    
    return results

# %%
# Variants to analyze
VARIANTS = ['full', 'hall', 'non_hall', 'answer', 'outside_answer', 'before_answer']

# Compute states for all samples
print("Computing hidden states for all samples and variants...")

all_sample_states = []  # List of dicts, one per sample

for i in tqdm(range(n_samples)):
    row_idx = int(row_indices[i])
    token_len = int(token_lengths[i])
    answer_span = all_answer_spans[i]
    hall_spans = all_hall_spans[i]
    
    states = compute_sample_variant_states(
        token_store, row_idx, token_len,
        answer_span, hall_spans, VARIANTS
    )
    all_sample_states.append(states)

print("Done!")

# %% [markdown]
# ## 4. Compute Trajectory Metrics Per Sample Per Variant
# 
# 对每个样本的每个 variant，计算 trajectory metrics。
# 
# 注意：某些 metrics 需要多个 layer 才能计算，所以我们直接用 hidden state 的统计量。

# %%
def compute_simple_metrics(state: np.ndarray) -> Dict[str, float]:
    """
    Compute simple metrics from hidden state (n_layers, hidden_dim).
    
    These are per-sample metrics that don't need cross-sample comparison.
    """
    if state is None:
        return {}
    
    n_layers, hidden_dim = state.shape
    
    # Layer-wise norms
    norms = np.linalg.norm(state, axis=1)  # (n_layers,)
    
    # Layer-to-layer changes
    if n_layers > 1:
        diffs = state[1:] - state[:-1]  # (n_layers-1, hidden_dim)
        step_norms = np.linalg.norm(diffs, axis=1)  # step sizes
        
        # Angles between consecutive layers
        a = state[:-1]
        b = state[1:]
        na = np.maximum(np.linalg.norm(a, axis=1), EPS)
        nb = np.maximum(np.linalg.norm(b, axis=1), EPS)
        cos_angles = np.sum(a * b, axis=1) / (na * nb)
        angles = np.arccos(np.clip(cos_angles, -1.0, 1.0))
    else:
        step_norms = np.array([0.0])
        angles = np.array([0.0])
    
    # Net displacement
    net_vec = state[-1] - state[0]
    z_mag = np.linalg.norm(net_vec)
    
    # End-to-end angle
    n0 = np.maximum(np.linalg.norm(state[0]), EPS)
    nL = np.maximum(np.linalg.norm(state[-1]), EPS)
    cos_end = np.dot(state[0], state[-1]) / (n0 * nL)
    z_ang = np.arccos(np.clip(cos_end, -1.0, 1.0))
    
    # Path length
    path_length = np.sum(step_norms)
    
    # Efficiency
    efficiency = z_mag / (path_length + EPS)
    
    return {
        'norm_mean': float(np.mean(norms)),
        'norm_std': float(np.std(norms)),
        'norm_final': float(norms[-1]),
        'step_mean': float(np.mean(step_norms)),
        'step_std': float(np.std(step_norms)),
        'angle_mean': float(np.mean(angles)),
        'angle_std': float(np.std(angles)),
        'z_mag': float(z_mag),
        'z_ang': float(z_ang),
        'path_length': float(path_length),
        'efficiency': float(efficiency),
        # Flatten state for distance computation
        '_state_flat': state.flatten().astype(np.float32),
    }

# %%
# Compute metrics for all samples and variants
print("Computing metrics for all samples...")

sample_metrics = []  # List of dicts with all metrics

for i in tqdm(range(n_samples)):
    sample_info = {
        'sample_idx': i,
        'label': labels[i],
        'has_hall': has_hall_mask[i],
        'has_answer': has_answer_mask[i],
    }
    
    for variant in VARIANTS:
        state = all_sample_states[i].get(variant)
        metrics = compute_simple_metrics(state)
        
        for key, value in metrics.items():
            if key != '_state_flat':
                sample_info[f'{variant}_{key}'] = value
        
        # Store flattened state for distance computation
        if '_state_flat' in metrics:
            sample_info[f'{variant}_state_flat'] = metrics['_state_flat']
        else:
            sample_info[f'{variant}_state_flat'] = None
    
    sample_metrics.append(sample_info)

metrics_df = pd.DataFrame(sample_metrics)
print(f"Computed metrics for {len(metrics_df)} samples")

# %% [markdown]
# ## 5. 建立 Correct 样本的参照分布
# 
# 用 correct 样本的 **full span** 特征建立"正常"基准。

# %%
print("="*70)
print("STEP 1: Establishing Reference Distribution from Correct Samples")
print("="*70)

# Get correct samples with valid full states
correct_mask = (labels == 1)
correct_with_full = correct_mask & metrics_df['full_state_flat'].notna()

print(f"\nCorrect samples: {correct_mask.sum()}")
print(f"Correct with valid full state: {correct_with_full.sum()}")

# Extract flattened states for correct samples
correct_states = np.stack([
    metrics_df.loc[i, 'full_state_flat'] 
    for i in metrics_df[correct_with_full].index
])
print(f"Correct states shape: {correct_states.shape}")

# Compute reference statistics
reference_mean = np.mean(correct_states, axis=0)
reference_std = np.std(correct_states, axis=0) + EPS

# For Mahalanobis distance, we need covariance (use PCA for high-dim)
# Simplify: use diagonal covariance (equivalent to standardized Euclidean)
print(f"\nReference distribution established:")
print(f"  Mean norm: {np.linalg.norm(reference_mean):.2f}")
print(f"  Std mean: {np.mean(reference_std):.4f}")

# Also compute reference for individual metrics
METRIC_NAMES = ['norm_mean', 'norm_final', 'step_mean', 'angle_mean', 'z_mag', 'z_ang', 'path_length', 'efficiency']

reference_metrics = {}
for metric in METRIC_NAMES:
    col = f'full_{metric}'
    if col in metrics_df.columns:
        values = metrics_df.loc[correct_mask, col].dropna()
        if len(values) > 10:
            reference_metrics[metric] = {
                'mean': values.mean(),
                'std': values.std() + EPS,
                'median': values.median(),
            }

print(f"\nReference metrics (from correct samples' full span):")
for metric, ref in reference_metrics.items():
    print(f"  {metric:15s}: mean={ref['mean']:.4f}, std={ref['std']:.4f}")

# %% [markdown]
# ## 6. 计算 Incorrect 样本各区域的异常分数
# 
# 异常分数 = 与 correct 参照分布的偏离程度

# %%
print("\n" + "="*70)
print("STEP 2: Computing Anomaly Scores for Incorrect Samples")
print("="*70)

def compute_anomaly_score_euclidean(state_flat: np.ndarray, ref_mean: np.ndarray) -> float:
    """Euclidean distance to reference centroid."""
    if state_flat is None:
        return np.nan
    return float(np.linalg.norm(state_flat - ref_mean))

def compute_anomaly_score_standardized(state_flat: np.ndarray, ref_mean: np.ndarray, ref_std: np.ndarray) -> float:
    """Standardized Euclidean distance (like Mahalanobis with diagonal covariance)."""
    if state_flat is None:
        return np.nan
    z = (state_flat - ref_mean) / ref_std
    return float(np.sqrt(np.sum(z ** 2)))

def compute_metric_zscore(value: float, ref_mean: float, ref_std: float) -> float:
    """Z-score of a metric relative to reference."""
    if np.isnan(value):
        return np.nan
    return (value - ref_mean) / ref_std

# %%
# Focus on incorrect samples with hallucination
incorrect_mask = (labels == 0)
incorrect_with_hall = incorrect_mask & has_hall_mask

print(f"Incorrect samples: {incorrect_mask.sum()}")
print(f"Incorrect with hallucination: {incorrect_with_hall.sum()}")

# Compute anomaly scores
anomaly_records = []

for i in metrics_df[incorrect_with_hall].index:
    record = {
        'sample_idx': i,
    }
    
    # State-based anomaly scores (Euclidean distance)
    for variant in ['full', 'hall', 'non_hall', 'answer', 'before_answer']:
        state_flat = metrics_df.loc[i, f'{variant}_state_flat']
        
        if state_flat is not None:
            # Euclidean distance
            record[f'{variant}_dist_euclidean'] = compute_anomaly_score_euclidean(
                state_flat, reference_mean
            )
            # Standardized distance
            record[f'{variant}_dist_standardized'] = compute_anomaly_score_standardized(
                state_flat, reference_mean, reference_std
            )
        else:
            record[f'{variant}_dist_euclidean'] = np.nan
            record[f'{variant}_dist_standardized'] = np.nan
    
    # Metric-based z-scores
    for metric in METRIC_NAMES:
        if metric not in reference_metrics:
            continue
        ref = reference_metrics[metric]
        
        for variant in ['full', 'hall', 'non_hall', 'answer', 'before_answer']:
            col = f'{variant}_{metric}'
            if col in metrics_df.columns:
                value = metrics_df.loc[i, col]
                record[f'{variant}_{metric}_zscore'] = compute_metric_zscore(
                    value, ref['mean'], ref['std']
                )
    
    anomaly_records.append(record)

anomaly_df = pd.DataFrame(anomaly_records)
print(f"\nComputed anomaly scores for {len(anomaly_df)} incorrect+hall samples")

# %% [markdown]
# ## 7. 配对比较：Hall vs Non-Hall 区域
# 
# 核心分析：在同一样本内，比较 hall 区域和 non-hall 区域的异常程度。

# %%
print("\n" + "="*70)
print("STEP 3: Paired Comparison - Hall vs Non-Hall")
print("="*70)

def paired_comparison(df: pd.DataFrame, col1: str, col2: str, name: str):
    """Perform paired comparison between two columns."""
    # Get valid pairs
    valid = df[[col1, col2]].dropna()
    
    if len(valid) < 10:
        print(f"\n{name}: Not enough valid pairs ({len(valid)})")
        return None
    
    x1 = valid[col1].values
    x2 = valid[col2].values
    diff = x1 - x2
    
    # Statistics
    mean_diff = np.mean(diff)
    std_diff = np.std(diff)
    
    # Paired t-test
    t_stat, t_pvalue = stats.ttest_rel(x1, x2)
    
    # Wilcoxon signed-rank test (non-parametric)
    try:
        w_stat, w_pvalue = stats.wilcoxon(x1, x2)
    except:
        w_stat, w_pvalue = np.nan, np.nan
    
    # Effect size (Cohen's d for paired data)
    cohen_d = mean_diff / (std_diff + EPS)
    
    # Count which is larger
    n_col1_larger = np.sum(diff > 0)
    n_col2_larger = np.sum(diff < 0)
    n_equal = np.sum(diff == 0)
    
    result = {
        'comparison': name,
        'n_pairs': len(valid),
        'mean_diff': mean_diff,
        'std_diff': std_diff,
        'cohen_d': cohen_d,
        't_statistic': t_stat,
        't_pvalue': t_pvalue,
        'wilcoxon_stat': w_stat,
        'wilcoxon_pvalue': w_pvalue,
        'n_first_larger': n_col1_larger,
        'n_second_larger': n_col2_larger,
        'pct_first_larger': n_col1_larger / len(valid) * 100,
    }
    
    return result

# %%
# Main comparison: Hall vs Non-Hall (state distance)
print("\n--- State-Based Distance (Euclidean to correct centroid) ---")

comparisons = []

# Hall vs Non-Hall
result = paired_comparison(
    anomaly_df,
    'hall_dist_euclidean',
    'non_hall_dist_euclidean',
    'Hall vs Non-Hall (Euclidean)'
)
if result:
    comparisons.append(result)
    print(f"\nHall vs Non-Hall:")
    print(f"  N pairs: {result['n_pairs']}")
    print(f"  Mean diff (hall - non_hall): {result['mean_diff']:.4f}")
    print(f"  Cohen's d: {result['cohen_d']:.3f}")
    print(f"  Wilcoxon p-value: {result['wilcoxon_pvalue']:.4e}")
    print(f"  Hall more anomalous: {result['n_first_larger']} ({result['pct_first_larger']:.1f}%)")
    print(f"  Non-Hall more anomalous: {result['n_second_larger']} ({100-result['pct_first_larger']:.1f}%)")

# Hall vs Full
result = paired_comparison(
    anomaly_df,
    'hall_dist_euclidean',
    'full_dist_euclidean',
    'Hall vs Full (Euclidean)'
)
if result:
    comparisons.append(result)

# Answer vs Before-Answer
result = paired_comparison(
    anomaly_df,
    'answer_dist_euclidean',
    'before_answer_dist_euclidean',
    'Answer vs Before-Answer (Euclidean)'
)
if result:
    comparisons.append(result)

# %%
# Standardized distance comparison
print("\n--- State-Based Distance (Standardized) ---")

result = paired_comparison(
    anomaly_df,
    'hall_dist_standardized',
    'non_hall_dist_standardized',
    'Hall vs Non-Hall (Standardized)'
)
if result:
    comparisons.append(result)
    print(f"\nHall vs Non-Hall (Standardized):")
    print(f"  Mean diff: {result['mean_diff']:.4f}")
    print(f"  Cohen's d: {result['cohen_d']:.3f}")
    print(f"  Hall more anomalous: {result['pct_first_larger']:.1f}%")

# %%
# Metric-based comparisons
print("\n--- Metric-Based Z-Score Comparisons ---")

for metric in ['z_mag', 'efficiency', 'angle_mean', 'norm_final']:
    hall_col = f'hall_{metric}_zscore'
    nonhall_col = f'non_hall_{metric}_zscore'
    
    if hall_col in anomaly_df.columns and nonhall_col in anomaly_df.columns:
        result = paired_comparison(
            anomaly_df,
            hall_col,
            nonhall_col,
            f'Hall vs Non-Hall ({metric} z-score)'
        )
        if result:
            comparisons.append(result)
            print(f"\n{metric}:")
            print(f"  Mean diff: {result['mean_diff']:.3f}, Cohen's d: {result['cohen_d']:.3f}")
            print(f"  Hall more extreme: {result['pct_first_larger']:.1f}%")

# %% [markdown]
# ## 8. 可视化

# %%
# Create visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 1. Distribution of distances
ax = axes[0, 0]
valid = anomaly_df[['hall_dist_euclidean', 'non_hall_dist_euclidean']].dropna()
ax.hist(valid['hall_dist_euclidean'], bins=30, alpha=0.6, label='Hall span', color='red')
ax.hist(valid['non_hall_dist_euclidean'], bins=30, alpha=0.6, label='Non-Hall span', color='blue')
ax.axvline(valid['hall_dist_euclidean'].mean(), color='red', linestyle='--', linewidth=2)
ax.axvline(valid['non_hall_dist_euclidean'].mean(), color='blue', linestyle='--', linewidth=2)
ax.set_xlabel('Distance to Correct Centroid')
ax.set_ylabel('Count')
ax.set_title('Anomaly Score Distribution')
ax.legend()

# 2. Paired scatter plot
ax = axes[0, 1]
ax.scatter(valid['non_hall_dist_euclidean'], valid['hall_dist_euclidean'], alpha=0.5, s=30)
lim = max(valid['hall_dist_euclidean'].max(), valid['non_hall_dist_euclidean'].max())
ax.plot([0, lim], [0, lim], 'k--', alpha=0.5, label='y=x')
ax.set_xlabel('Non-Hall Distance')
ax.set_ylabel('Hall Distance')
ax.set_title('Paired Comparison: Hall vs Non-Hall')
n_above = (valid['hall_dist_euclidean'] > valid['non_hall_dist_euclidean']).sum()
ax.text(0.05, 0.95, f'Hall > Non-Hall: {n_above}/{len(valid)} ({n_above/len(valid)*100:.1f}%)',
        transform=ax.transAxes, va='top', fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat'))
ax.legend()

# 3. Difference distribution
ax = axes[0, 2]
diff = valid['hall_dist_euclidean'] - valid['non_hall_dist_euclidean']
ax.hist(diff, bins=30, alpha=0.7, color='purple', edgecolor='black')
ax.axvline(0, color='black', linestyle='-', linewidth=2)
ax.axvline(diff.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean={diff.mean():.2f}')
ax.set_xlabel('Hall Distance - Non-Hall Distance')
ax.set_ylabel('Count')
ax.set_title('Difference Distribution')
ax.legend()

# 4. Multiple variants comparison
ax = axes[1, 0]
variant_means = {}
for variant in ['full', 'hall', 'non_hall', 'answer', 'before_answer']:
    col = f'{variant}_dist_euclidean'
    if col in anomaly_df.columns:
        values = anomaly_df[col].dropna()
        if len(values) > 0:
            variant_means[variant] = values.mean()

if variant_means:
    variants = list(variant_means.keys())
    means = [variant_means[v] for v in variants]
    colors = ['gray', 'red', 'blue', 'green', 'orange'][:len(variants)]
    bars = ax.bar(variants, means, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Mean Distance to Correct Centroid')
    ax.set_title('Average Anomaly Score by Span Type')
    ax.set_xticklabels(variants, rotation=45, ha='right')
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{m:.1f}', ha='center', va='bottom', fontsize=9)

# 5. Metric-specific z-scores
ax = axes[1, 1]
metric_diffs = {}
for metric in ['z_mag', 'efficiency', 'angle_mean', 'norm_final']:
    hall_col = f'hall_{metric}_zscore'
    nonhall_col = f'non_hall_{metric}_zscore'
    if hall_col in anomaly_df.columns and nonhall_col in anomaly_df.columns:
        valid_metric = anomaly_df[[hall_col, nonhall_col]].dropna()
        if len(valid_metric) > 10:
            # Use absolute z-scores to measure "extremeness"
            hall_extreme = np.abs(valid_metric[hall_col]).mean()
            nonhall_extreme = np.abs(valid_metric[nonhall_col]).mean()
            metric_diffs[metric] = (hall_extreme, nonhall_extreme)

if metric_diffs:
    metrics = list(metric_diffs.keys())
    x = np.arange(len(metrics))
    width = 0.35
    hall_vals = [metric_diffs[m][0] for m in metrics]
    nonhall_vals = [metric_diffs[m][1] for m in metrics]
    
    ax.bar(x - width/2, hall_vals, width, label='Hall', color='red', alpha=0.7)
    ax.bar(x + width/2, nonhall_vals, width, label='Non-Hall', color='blue', alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=45, ha='right')
    ax.set_ylabel('Mean |Z-Score|')
    ax.set_title('Metric Extremeness by Span Type')
    ax.legend()

# 6. Summary statistics table
ax = axes[1, 2]
ax.axis('off')

summary_text = "SUMMARY\n" + "="*40 + "\n\n"

# Key result
if len(comparisons) > 0:
    main_result = [c for c in comparisons if c['comparison'] == 'Hall vs Non-Hall (Euclidean)']
    if main_result:
        r = main_result[0]
        summary_text += f"Main Finding (Hall vs Non-Hall):\n"
        summary_text += f"  N samples: {r['n_pairs']}\n"
        summary_text += f"  Hall more anomalous: {r['pct_first_larger']:.1f}%\n"
        summary_text += f"  Cohen's d: {r['cohen_d']:.3f}\n"
        summary_text += f"  p-value: {r['wilcoxon_pvalue']:.2e}\n\n"
        
        if r['pct_first_larger'] > 60:
            summary_text += "→ Signal primarily in HALLUCINATION region\n"
        elif r['pct_first_larger'] < 40:
            summary_text += "→ Signal primarily in NON-HALL region\n"
        else:
            summary_text += "→ Signal DISTRIBUTED across regions\n"

ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.savefig('signal_localization_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 9. 结果汇总

# %%
print("\n" + "="*70)
print("FINAL RESULTS: Signal Localization Analysis")
print("="*70)

print(f"\nDataset: {DATASET}")
print(f"Model: {MODEL}")
print(f"Analysis subset: {len(anomaly_df)} incorrect samples with hallucination")

print("\n--- Key Findings ---")

comparison_df = pd.DataFrame(comparisons)
if len(comparison_df) > 0:
    print("\nPaired Comparisons:")
    print(comparison_df[['comparison', 'n_pairs', 'mean_diff', 'cohen_d', 'pct_first_larger', 'wilcoxon_pvalue']].to_string(index=False))

# Main conclusion
main_results = comparison_df[comparison_df['comparison'].str.contains('Hall vs Non-Hall')]
if len(main_results) > 0:
    euclidean_result = main_results[main_results['comparison'].str.contains('Euclidean')]
    if len(euclidean_result) > 0:
        r = euclidean_result.iloc[0]
        
        print("\n" + "="*70)
        print("CONCLUSION")
        print("="*70)
        
        print(f"\nQuestion: Where does the error signal come from?")
        print(f"\nMethod: Compared anomaly scores (distance to correct centroid)")
        print(f"        within {r['n_pairs']} incorrect samples that have hallucination")
        
        pct = r['pct_first_larger']
        d = r['cohen_d']
        p = r['wilcoxon_pvalue']
        
        print(f"\nResults:")
        print(f"  - Hall span more anomalous in {pct:.1f}% of samples")
        print(f"  - Effect size (Cohen's d): {d:.3f}")
        print(f"  - Statistical significance: p = {p:.2e}")
        
        if pct > 65 and d > 0.3:
            print(f"\n→ STRONG evidence: Error signal concentrated in HALLUCINATION regions")
        elif pct > 55 and d > 0.1:
            print(f"\n→ MODERATE evidence: Error signal somewhat concentrated in HALLUCINATION regions")
        elif pct < 45 and d < -0.1:
            print(f"\n→ MODERATE evidence: Error signal concentrated in NON-HALLUCINATION regions")
        elif pct < 35 and d < -0.3:
            print(f"\n→ STRONG evidence: Error signal concentrated in NON-HALLUCINATION regions")
        else:
            print(f"\n→ Error signal appears DISTRIBUTED across both regions")

# %%
# Save results
results_dir = Path(f"signal_localization_{DATASET}_{MODEL}")
results_dir.mkdir(exist_ok=True)

anomaly_df.to_csv(results_dir / "anomaly_scores.csv", index=False)
comparison_df.to_csv(results_dir / "paired_comparisons.csv", index=False)

print(f"\nResults saved to {results_dir}/")

# %% [markdown]
# ## 10. 补充分析：Token 级别的信号定位
# 
# 如果需要更细粒度的分析，可以看每个 token 的异常程度。

# %%
def analyze_token_level_anomaly(
    token_store: TokenStore,
    row_idx: int,
    reference_mean: np.ndarray,
    hall_spans: Optional[SpanSet],
    token_len: int,
    n_layers: int,
    hidden_dim: int,
) -> Optional[Dict]:
    """Analyze token-level anomaly within a single sample."""
    
    if hall_spans is None or hall_spans.is_empty():
        return None
    
    # Get all tokens
    all_tokens = token_store.read_full(row_idx)  # (T, L, H)
    if len(all_tokens) == 0:
        return None
    
    # Reshape reference for comparison
    ref = reference_mean.reshape(n_layers, hidden_dim)
    
    # Compute per-token distance to reference
    token_distances = []
    for t in range(len(all_tokens)):
        dist = np.linalg.norm(all_tokens[t] - ref)
        token_distances.append(dist)
    token_distances = np.array(token_distances)
    
    # Identify hall vs non-hall tokens
    hall_mask = np.zeros(len(all_tokens), dtype=bool)
    for span in hall_spans.spans:
        start = max(0, min(span.start, len(all_tokens)))
        end = max(start, min(span.end, len(all_tokens)))
        hall_mask[start:end] = True
    
    hall_distances = token_distances[hall_mask]
    non_hall_distances = token_distances[~hall_mask]
    
    if len(hall_distances) < 1 or len(non_hall_distances) < 1:
        return None
    
    return {
        'n_tokens': len(all_tokens),
        'n_hall_tokens': hall_mask.sum(),
        'n_non_hall_tokens': (~hall_mask).sum(),
        'hall_dist_mean': float(np.mean(hall_distances)),
        'non_hall_dist_mean': float(np.mean(non_hall_distances)),
        'hall_dist_max': float(np.max(hall_distances)),
        'non_hall_dist_max': float(np.max(non_hall_distances)),
    }

# %%
# Token-level analysis (sample a subset for efficiency)
print("\n--- Token-Level Analysis ---")

n_layers = token_store.n_layers
hidden_dim = token_store.hidden_dim

# Sample some incorrect+hall samples
sample_indices = metrics_df[incorrect_with_hall].index[:50].tolist()

token_results = []
for i in tqdm(sample_indices, desc="Token-level analysis"):
    row_idx = int(row_indices[i])
    token_len = int(token_lengths[i])
    hall_spans = all_hall_spans[i]
    
    result = analyze_token_level_anomaly(
        token_store, row_idx, reference_mean,
        hall_spans, token_len, n_layers, hidden_dim
    )
    
    if result:
        result['sample_idx'] = i
        token_results.append(result)

if token_results:
    token_df = pd.DataFrame(token_results)
    
    print(f"\nToken-level analysis on {len(token_df)} samples:")
    print(f"  Mean hall token distance: {token_df['hall_dist_mean'].mean():.2f}")
    print(f"  Mean non-hall token distance: {token_df['non_hall_dist_mean'].mean():.2f}")
    
    # Paired comparison at token level
    diff = token_df['hall_dist_mean'] - token_df['non_hall_dist_mean']
    t_stat, p_val = stats.ttest_rel(token_df['hall_dist_mean'], token_df['non_hall_dist_mean'])
    
    print(f"\n  Mean difference (hall - non_hall): {diff.mean():.2f}")
    print(f"  Paired t-test p-value: {p_val:.4e}")
    print(f"  % samples where hall tokens more anomalous: {(diff > 0).mean()*100:.1f}%")

# %%
print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)