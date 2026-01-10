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

# %%
import pandas as pd
import json
import numpy as np

# 设置路径
base_path = "../storage/runs/run_20251217_064837_m1_d7/analysis/axis2/Qwen2-7B-Instruct/gsm8k/en/is_correct"

# 1. 读取 span evaluation 结果
span_eval = pd.read_parquet(f"{base_path}/axis2_span_eval.parquet")

# 2. 读取 delta 分析
span_delta = pd.read_parquet(f"{base_path}/axis2_span_delta.parquet")

# 3. 读取 span quality
with open(f"{base_path}/axis2_span_quality.json", "r") as f:
    span_quality = json.load(f)

# 4. 读取 length evaluation
with open(f"{base_path}/axis2_length_eval.json", "r") as f:
    length_eval = json.load(f)

# %%
# 找出表现最好的 metric-variant 组合
print("Top 10 metric-variant combinations by AUROC:")
print(span_eval.nlargest(10, 'auroc')[['variant', 'metric', 'auroc', 'direction', 'mean_tokens']])
print()

# 找出每个 variant 的最佳 metric
print("\nBest metric for each variant:")
best_per_variant = span_eval.sort_values('auroc', ascending=False).groupby('variant').first()
print(best_per_variant[['metric', 'auroc', 'mean_tokens']].sort_values('auroc', ascending=False))

# %%
# 选择一个好的指标（比如 z_mag）
metric_name = 'coe_c'  # 或者用上面找到的最佳指标

metric_comparison = span_eval[span_eval['metric'] == metric_name].sort_values('auroc', ascending=False)
print(f"\nAUROC for '{metric_name}' across different spans:")
print(metric_comparison[['variant', 'auroc', 'mean_tokens']])

# 可视化
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.bar(metric_comparison['variant'], metric_comparison['auroc'])
plt.xticks(rotation=45, ha='right')
plt.ylabel('AUROC')
plt.title(f'{metric_name} performance across span variants')
plt.tight_layout()
plt.show()

# %%
# 选择指标
metric_name = 'curvature_mean_scaled'

# 准备数据
selected_variants = ['full', 'before_answer', 'hall']
metric_comparison = span_eval[
    (span_eval['metric'] == metric_name) & 
    (span_eval['variant'].isin(selected_variants))
].copy()

# 重命名
variant_names = {
    'full': 'Full',
    'before_answer': 'Reasoning', 
    'hall': 'Hallucination'
}
metric_comparison['display_name'] = metric_comparison['variant'].map(variant_names)

# 排序
metric_comparison = metric_comparison.sort_values('auroc', ascending=False)

print(f"\n{metric_name} AUROC across spans:")
for _, row in metric_comparison.iterrows():
    print(f"{row['display_name']:15s}: {row['auroc']:.3f} (n={row['n_valid']})")

# 简洁的可视化
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 6))

# 柱状图
x_pos = range(len(metric_comparison))
bars = ax.bar(x_pos, metric_comparison['auroc'], 
               color=['#1f77b4', '#ff7f0e', '#2ca02c'], 
               alpha=0.8, edgecolor='black', linewidth=1)

# 设置x轴
ax.set_xticks(x_pos)
ax.set_xticklabels(metric_comparison['display_name'], fontsize=12)

# 添加数值标签
for i, (auroc, n_valid) in enumerate(zip(metric_comparison['auroc'], metric_comparison['n_valid'])):
    ax.text(i, auroc + 0.01, f'{auroc:.3f}', 
            ha='center', va='bottom', fontsize=11, fontweight='bold')

# 参考线
ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.3, linewidth=1)

# 设置范围和标签
ax.set_ylim(0, 0.9)
ax.set_ylabel('AUROC', fontsize=12)
ax.set_title(f'{metric_name.upper()} Performance by Span Type', fontsize=14, pad=10)

# 网格
ax.grid(True, axis='y', alpha=0.2)

# 去除上边和右边的边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()

# 简单的对比
full_auroc = metric_comparison[metric_comparison['variant'] == 'full']['auroc'].values[0]
print(f"\nRelative to Full ({full_auroc:.3f}):")
for _, row in metric_comparison.iterrows():
    if row['variant'] != 'full':
        diff = row['auroc'] - full_auroc
        print(f"  {row['display_name']}: {diff:+.3f}")

# %%
# 可以进一步分析
hall_samples = analysis_df[token_counts_dict['hall'] > 0].copy()

# 将hall样本分为correct和incorrect
hall_correct = hall_samples[hall_samples['is_correct'] == True]
hall_incorrect = hall_samples[hall_samples['is_correct'] == False]

print(f"Hall samples breakdown:")
print(f"Correct despite hallucination: {len(hall_correct)} ({len(hall_correct)/len(hall_samples)*100:.1f}%)")
print(f"Incorrect with hallucination: {len(hall_incorrect)} ({len(hall_incorrect)/len(hall_samples)*100:.1f}%)")

# 查看这两组的response示例
print("\nExample of correct despite hallucination:")
if len(hall_correct) > 0:
    sample = hall_correct.iloc[0]
    print(f"Response: {sample['response_text_display'][:200]}...")

# %%
# 查看相对于 full span 的变化
print("\nChanges relative to 'full' span:")
print(span_delta.sort_values('delta_auroc', key=abs, ascending=False).head(10))

# 找出提升最大的 variant-metric 组合
improvements = span_delta[span_delta['delta_auroc'] > 0].sort_values('delta_auroc', ascending=False)
print(f"\nTop improvements over 'full' span:")
print(improvements.head(10))

# %%
# 创建 metric x variant 的 AUROC 热力图
import seaborn as sns

# 准备数据
pivot_data = span_eval.pivot(index='metric', columns='variant', values='auroc')

# 只选择表现较好的 metrics
top_metrics = span_eval.groupby('metric')['auroc'].max().nlargest(15).index
pivot_filtered = pivot_data.loc[top_metrics]

plt.figure(figsize=(12, 8))
sns.heatmap(pivot_filtered, annot=True, fmt='.3f', cmap='RdYlBu_r', center=0.5)
plt.title('AUROC across metrics and span variants')
plt.tight_layout()
plt.show()

# %%
# 1. 首先加载必要的数据
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# 加载之前保存的结果
axis2_results = load_axis2_results(out_dir)
span_eval = axis2_results['span_eval']
sample_scores = axis2_results['sample_scores']
token_counts = axis2_results['token_counts']

# 获取标签（从sample_scores中）
labels = sample_scores['label'].values

# 2. 找出有hallucination的样本
hall_valid_mask = token_counts['hall'].values > 0
hall_sample_indices = np.where(hall_valid_mask)[0]
print(f"Found {len(hall_sample_indices)} samples with hallucination spans")

# 3. 实现归因对比分析
def compute_matched_comparison(sample_scores, labels, variants, metric_name, sample_mask):
    """在指定样本子集上比较不同variants的表现"""
    results = {}
    
    for variant in variants:
        score_col = f"{variant}__{metric_name}"
        
        if score_col not in sample_scores.columns:
            print(f"Warning: {score_col} not found")
            continue
            
        # 获取该variant在指定样本上的scores
        scores = sample_scores.loc[sample_mask, score_col].values
        y_subset = labels[sample_mask]
        
        # 过滤掉NaN
        valid = ~np.isnan(scores)
        if valid.sum() < 10:
            print(f"Warning: {variant} has only {valid.sum()} valid samples")
            continue
            
        # 计算AUROC
        from sklearn.metrics import roc_auc_score
        try:
            auroc = roc_auc_score(y_subset[valid], scores[valid])
            results[variant] = {
                'auroc': auroc,
                'n_valid': valid.sum()
            }
        except Exception as e:
            print(f"Error computing AUROC for {variant}: {e}")
    
    return results

# 4. 在hallucination子集上比较不同spans
metric_name = 'coe_c'  # 或其他指标
variants_to_compare = ['full', 'hall', 'non_hall', 'answer', 'outside_answer', 'before_answer']

print(f"\n=== Attribution Analysis on Hallucination Subset ===")
print(f"Metric: {metric_name}")
print(f"Samples with hallucination: {hall_valid_mask.sum()}/{len(labels)}")

hall_results = compute_matched_comparison(
    sample_scores, 
    labels, 
    variants_to_compare, 
    metric_name,
    hall_valid_mask
)

# 5. 打印结果
print("\nAUROC comparison on samples WITH hallucination:")
print("-" * 50)
sorted_results = sorted(hall_results.items(), key=lambda x: x[1]['auroc'], reverse=True)
for variant, info in sorted_results:
    print(f"{variant:20s}: AUROC={info['auroc']:.3f} (n={info['n_valid']})")

# 6. 计算关键对比
if 'hall' in hall_results and 'non_hall' in hall_results:
    delta = hall_results['hall']['auroc'] - hall_results['non_hall']['auroc']
    print(f"\nKey insight: hall - non_hall = {delta:+.3f}")
    if delta > 0.1:
        print("→ Signal primarily from hallucination regions")
    elif delta < -0.1:
        print("→ Signal primarily from non-hallucination regions")
    else:
        print("→ Signal distributed across both regions")

# 7. 可视化对比
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 左图：在hallucination子集上的表现
variants = list(hall_results.keys())
aurocs = [hall_results[v]['auroc'] for v in variants]
n_samples = [hall_results[v]['n_valid'] for v in variants]

ax1.barh(variants, aurocs, color='skyblue', edgecolor='navy', alpha=0.7)
for i, (auroc, n) in enumerate(zip(aurocs, n_samples)):
    ax1.text(auroc + 0.01, i, f'{auroc:.3f} (n={n})', va='center')

ax1.axvline(x=0.5, color='red', linestyle='--', alpha=0.5)
ax1.set_xlabel('AUROC', fontsize=12)
ax1.set_title(f'{metric_name} on Hallucination Subset\n({hall_valid_mask.sum()} samples)', fontsize=14)
ax1.set_xlim(0, 1)
ax1.grid(True, axis='x', alpha=0.3)

# 右图：对比关键variants
key_comparisons = [
    ('hall', 'non_hall', 'Hall vs Non-hall'),
    ('hall', 'full', 'Hall vs Full'),
    ('answer', 'outside_answer', 'Answer vs Outside')
]

comparison_data = []
for v1, v2, label in key_comparisons:
    if v1 in hall_results and v2 in hall_results:
        comparison_data.append({
            'label': label,
            'v1_auroc': hall_results[v1]['auroc'],
            'v2_auroc': hall_results[v2]['auroc'],
            'delta': hall_results[v1]['auroc'] - hall_results[v2]['auroc']
        })

if comparison_data:
    x = np.arange(len(comparison_data))
    width = 0.35
    
    labels = [d['label'] for d in comparison_data]
    v1_scores = [d['v1_auroc'] for d in comparison_data]
    v2_scores = [d['v2_auroc'] for d in comparison_data]
    
    bars1 = ax2.bar(x - width/2, v1_scores, width, label='First variant', color='#3498db', alpha=0.8)
    bars2 = ax2.bar(x + width/2, v2_scores, width, label='Second variant', color='#e74c3c', alpha=0.8)
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 添加差值
    for i, d in enumerate(comparison_data):
        y_pos = max(v1_scores[i], v2_scores[i]) + 0.05
        ax2.text(i, y_pos, f'Δ={d["delta"]:+.3f}', 
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax2.set_ylabel('AUROC', fontsize=12)
    ax2.set_title('Key Span Comparisons', fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha='right')
    ax2.legend()
    ax2.grid(True, axis='y', alpha=0.3)
    ax2.set_ylim(0, 1)

plt.tight_layout()
plt.show()

# 8. 额外分析：在没有hallucination的样本上做同样分析
no_hall_mask = ~hall_valid_mask
if no_hall_mask.sum() > 100:  # 确保有足够样本
    print(f"\n=== Control: Analysis on NON-hallucination Subset ===")
    print(f"Samples without hallucination: {no_hall_mask.sum()}")
    
    no_hall_results = compute_matched_comparison(
        sample_scores,
        labels,
        ['full', 'answer', 'outside_answer', 'before_answer'],
        metric_name,
        no_hall_mask
    )
    
    print("\nAUROC comparison on samples WITHOUT hallucination:")
    print("-" * 50)
    for variant, info in sorted(no_hall_results.items(), key=lambda x: x[1]['auroc'], reverse=True):
        print(f"{variant:20s}: AUROC={info['auroc']:.3f} (n={info['n_valid']})")

# %%
