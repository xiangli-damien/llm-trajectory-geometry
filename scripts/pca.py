#!/usr/bin/env python
# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # MMLU Multi-Layer PCA Analysis
# 
# This notebook performs PCA analysis across all layers for MMLU dataset and visualizes how PC scores evolve through the model layers.

# %% [markdown]
# ## 1. Setup and Imports

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import json
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from scipy import stats

# Import LTG modules
from ltg.analysis.io import RunStore
from ltg.analysis.types import FilterSpec
from ltg.analysis.states import TokenStore
from ltg.analysis.metrics.axis1_cache import compute_cache
from ltg.analysis.metrics.axis1_metrics import scalar_metrics_from_cache
from sklearn.metrics import roc_auc_score

# %% [markdown]
# ## 2. Configuration

# %%
@dataclass
class PCAAnalysisConfig:
    """Configuration for PCA analysis."""
    # Data source
    run_dir: str = "storage/runs/run_20250105_120000_m1_d1"
    model: str = "Qwen2-7B-Instruct"
    dataset: str = "mmlu"
    language: str = "en"
    
    # PCA settings
    n_components: int = 20  # Number of PCA components to compute
    standardize: bool = True  # Whether to standardize before PCA
    
    # Visualization settings
    n_pcs_to_plot: int = 9  # Number of top PCs to visualize
    plot_pc_evolution: bool = True
    plot_pc_differences: bool = True
    plot_auroc_evolution: bool = True
    plot_subject_analysis: bool = True
    
    # Output settings
    save_figures: bool = True
    figure_dir: str = "results/mmlu_multilayer_pca"
    figure_dpi: int = 300

CONFIG = PCAAnalysisConfig()

# Create output directory
if CONFIG.save_figures:
    Path(CONFIG.figure_dir).mkdir(parents=True, exist_ok=True)
    print(f"Figures will be saved to: {CONFIG.figure_dir}")

# %% [markdown]
# ## 3. Data Loading Functions

# %%
def load_mmlu_data_with_layers(config: PCAAnalysisConfig):
    """Load MMLU data and prepare for multi-layer analysis."""
    print("Loading MMLU data...")
    
    # Set up filter
    filter_spec = FilterSpec(
        require_in_zarr=True,
        verbose=True
    )
    
    # Open the run store
    store = RunStore.open(
        run_dir=config.run_dir,
        model=config.model,
        dataset=config.dataset,
        language=config.language,
        filter_spec=filter_spec,
        label_col="is_correct"
    )
    
    print(f"\nLoaded {store.info.n_samples} samples")
    print(f"  Correct: {store.info.n_correct}, Incorrect: {store.info.n_incorrect}")
    print(f"  Layers: {store.info.n_layers}, Hidden dim: {store.info.hidden_dim}")
    print(f"  Accuracy: {store.info.accuracy:.2%}")
    
    return store


def extract_mmlu_metadata(store):
    """Extract MMLU-specific metadata including subjects."""
    subjects = []
    
    for _, row in store.analysis_df.iterrows():
        if pd.notna(row.get("meta")):
            try:
                meta = json.loads(row["meta"]) if isinstance(row["meta"], str) else row["meta"]
                if isinstance(meta, dict) and "subject" in meta:
                    subjects.append(meta["subject"])
                else:
                    subjects.append("unknown")
            except:
                subjects.append("unknown")
        else:
            subjects.append("unknown")
    
    store.analysis_df["subject"] = subjects
    
    # Print subject distribution
    print("\nSubject distribution:")
    subject_counts = store.analysis_df["subject"].value_counts()
    for subject, count in subject_counts.head(10).items():
        print(f"  {subject}: {count}")
    
    return store

# %% [markdown]
# ## 4. Multi-Layer State Extraction

# %%
def extract_multilayer_states(store, use_mean_states=True):
    """
    Extract hidden states for all layers.
    
    Args:
        store: RunStore instance
        use_mean_states: If True, use pre-computed mean states; 
                        if False, compute from token stream
    
    Returns:
        states: Array of shape (n_samples, n_layers, hidden_dim)
        metadata: DataFrame with sample metadata
    """
    if use_mean_states:
        # Use pre-computed mean states
        print("Loading pre-computed mean states...")
        states = store.load_mean_states()
        
    else:
        # Compute from token stream (more flexible but slower)
        print("Computing mean states from token stream...")
        if not store.has_token_stream():
            raise ValueError("Token stream not available")
        
        token_store = store.get_token_store()
        states = []
        
        for row_idx in tqdm(store.row_indices, desc="Computing states"):
            # Get all tokens for this sample
            full_states = token_store.read_full(int(row_idx))
            if full_states.shape[0] == 0:
                # Empty response
                mean_state = np.full((token_store.n_layers, token_store.hidden_dim), 
                                   np.nan, dtype=np.float32)
            else:
                # Compute mean across tokens
                mean_state = full_states.mean(axis=0)
            states.append(mean_state)
        
        states = np.stack(states, axis=0)
    
    # Create metadata DataFrame
    metadata = store.analysis_df[['sample_index', 'is_correct', 'subject']].copy()
    metadata['label'] = store.labels
    
    print(f"\nExtracted states shape: {states.shape}")
    return states, metadata

# %% [markdown]
# ## 5. Layer-wise PCA Analysis

# %%
@dataclass
class LayerPCAResult:
    """Results from PCA on a single layer."""
    layer_idx: int
    pca: PCA
    scaler: Optional[StandardScaler]
    scores: np.ndarray  # PC scores
    explained_variance_ratio: np.ndarray
    auroc_per_pc: np.ndarray  # AUROC for each PC


def perform_layerwise_pca(states, labels, config: PCAAnalysisConfig):
    """
    Perform PCA independently on each layer.
    
    Args:
        states: Hidden states (n_samples, n_layers, hidden_dim)
        labels: Binary labels
        config: Analysis configuration
    
    Returns:
        results: List of LayerPCAResult for each layer
    """
    n_samples, n_layers, hidden_dim = states.shape
    results = []
    
    print(f"\nPerforming layer-wise PCA with {config.n_components} components...")
    
    for layer_idx in tqdm(range(n_layers), desc="PCA by layer"):
        # Get states for this layer
        layer_states = states[:, layer_idx, :]
        
        # Skip if too many NaN values
        if np.isnan(layer_states).sum() > 0.1 * layer_states.size:
            print(f"  Warning: Layer {layer_idx} has too many NaN values, skipping")
            continue
        
        # Handle any remaining NaN values
        layer_states = np.nan_to_num(layer_states, 0)
        
        # Standardize if requested
        scaler = None
        if config.standardize:
            scaler = StandardScaler()
            layer_states_scaled = scaler.fit_transform(layer_states)
        else:
            layer_states_scaled = layer_states
        
        # Perform PCA
        n_comp_actual = min(config.n_components, hidden_dim, n_samples - 1)
        pca = PCA(n_components=n_comp_actual)
        scores = pca.fit_transform(layer_states_scaled)
        
        # Compute AUROC for each PC
        auroc_per_pc = []
        for pc_idx in range(n_comp_actual):
            try:
                auroc = roc_auc_score(labels, scores[:, pc_idx])
                # Take max of auroc and 1-auroc (direction doesn't matter)
                auroc = max(auroc, 1 - auroc)
            except:
                auroc = 0.5
            auroc_per_pc.append(auroc)
        
        auroc_per_pc = np.array(auroc_per_pc)
        
        result = LayerPCAResult(
            layer_idx=layer_idx,
            pca=pca,
            scaler=scaler,
            scores=scores,
            explained_variance_ratio=pca.explained_variance_ratio_,
            auroc_per_pc=auroc_per_pc
        )
        
        results.append(result)
    
    return results


def aggregate_pca_scores_across_layers(pca_results: List[LayerPCAResult], 
                                      n_components: int) -> np.ndarray:
    """
    Aggregate PC scores across layers into a single array.
    
    Args:
        pca_results: List of LayerPCAResult
        n_components: Number of components to include
    
    Returns:
        Z: Array of shape (n_samples, n_layers, n_components)
    """
    # Get dimensions
    n_layers = len(pca_results)
    n_samples = pca_results[0].scores.shape[0]
    
    # Initialize array
    Z = np.zeros((n_samples, n_layers, n_components))
    
    for i, result in enumerate(pca_results):
        n_comp_available = min(n_components, result.scores.shape[1])
        Z[:, i, :n_comp_available] = result.scores[:, :n_comp_available]
    
    return Z

# %% [markdown]
# ## 6. Visualization Functions

# %%
def plot_pc_evolution(Z: np.ndarray, 
                     labels: np.ndarray, 
                     pca_results: List[LayerPCAResult],
                     metadata: pd.DataFrame,
                     config: PCAAnalysisConfig):
    """
    Plot PC score evolution across layers for correct vs incorrect.
    
    Args:
        Z: PC scores (n_samples, n_layers, n_components)
        labels: Binary labels
        pca_results: Layer-wise PCA results
        metadata: Sample metadata
        config: Analysis configuration
    """
    n_layers = Z.shape[1]
    layers = np.arange(n_layers)
    
    correct_mask = labels == 1
    incorrect_mask = labels == 0
    
    # Determine grid layout
    n_pcs = min(config.n_pcs_to_plot, Z.shape[2])
    n_cols = 3
    n_rows = (n_pcs + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    # Define colors
    correct_color = '#2ecc71'
    incorrect_color = '#e74c3c'
    
    for k in range(n_pcs):
        row = k // n_cols
        col = k % n_cols
        ax = axes[row, col]
        
        # Compute statistics
        correct_mean = Z[correct_mask, :, k].mean(axis=0)
        incorrect_mean = Z[incorrect_mask, :, k].mean(axis=0)
        
        # Standard error of mean
        correct_sem = Z[correct_mask, :, k].std(axis=0) / np.sqrt(correct_mask.sum())
        incorrect_sem = Z[incorrect_mask, :, k].std(axis=0) / np.sqrt(incorrect_mask.sum())
        
        # Plot means with error bands
        ax.plot(layers, correct_mean, color=correct_color,
                linewidth=2, label='Correct', marker='o', markersize=4)
        ax.fill_between(layers,
                       correct_mean - correct_sem,
                       correct_mean + correct_sem,
                       color=correct_color, alpha=0.2)
        
        ax.plot(layers, incorrect_mean, color=incorrect_color,
                linewidth=2, label='Incorrect', marker='o', markersize=4)
        ax.fill_between(layers,
                       incorrect_mean - incorrect_sem,
                       incorrect_mean + incorrect_sem,
                       color=incorrect_color, alpha=0.2)
        
        # Get average explained variance for this PC
        evr_values = [r.explained_variance_ratio[k] if k < len(r.explained_variance_ratio) else 0 
                      for r in pca_results]
        avg_evr = np.mean(evr_values) * 100
        
        # Labels and styling
        ax.set_title(f'PC{k+1} ({avg_evr:.1f}% avg var)', fontsize=12)
        ax.set_xlabel('Layer')
        ax.set_ylabel('PC Score')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-0.5, n_layers - 0.5)
    
    # Hide unused subplots
    for k in range(n_pcs, n_rows * n_cols):
        row = k // n_cols
        col = k % n_cols
        axes[row, col].set_visible(False)
    
    plt.suptitle(f'PC Evolution Across Layers - MMLU ({config.model})',
                fontsize=16, y=1.02)
    plt.tight_layout()
    
    if config.save_figures:
        save_path = Path(config.figure_dir) / "pc_evolution.png"
        plt.savefig(save_path, dpi=config.figure_dpi, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


def plot_pc_differences(Z: np.ndarray, 
                       labels: np.ndarray,
                       pca_results: List[LayerPCAResult],
                       config: PCAAnalysisConfig):
    """
    Plot PC score differences (incorrect - correct) across layers.
    """
    n_layers = Z.shape[1]
    layers = np.arange(n_layers)
    
    correct_mask = labels == 1
    incorrect_mask = labels == 0
    
    # Determine grid layout
    n_pcs = min(config.n_pcs_to_plot, Z.shape[2])
    n_cols = 3
    n_rows = (n_pcs + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for k in range(n_pcs):
        row = k // n_cols
        col = k % n_cols
        ax = axes[row, col]
        
        # Compute differences
        correct_mean = Z[correct_mask, :, k].mean(axis=0)
        incorrect_mean = Z[incorrect_mask, :, k].mean(axis=0)
        diff = incorrect_mean - correct_mean
        
        # Statistical significance (t-test at each layer)
        p_values = []
        for layer in range(n_layers):
            _, p_val = stats.ttest_ind(
                Z[incorrect_mask, layer, k],
                Z[correct_mask, layer, k]
            )
            p_values.append(p_val)
        p_values = np.array(p_values)
        
        # Plot difference
        ax.plot(layers, diff, color='#3498db', linewidth=2, marker='o', markersize=4)
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        
        # Mark significant differences
        sig_mask = p_values < 0.05
        if sig_mask.any():
            sig_layers = layers[sig_mask]
            sig_diff = diff[sig_mask]
            ax.scatter(sig_layers, sig_diff, color='red', s=100, marker='*', 
                      zorder=5, label='p < 0.05')
        
        # Fill positive and negative regions
        ax.fill_between(layers, 0, diff, where=(diff >= 0),
                       color='#e74c3c', alpha=0.2, label='Inc > Cor')
        ax.fill_between(layers, 0, diff, where=(diff < 0),
                       color='#2ecc71', alpha=0.2, label='Cor > Inc')
        
        # Get average explained variance
        evr_values = [r.explained_variance_ratio[k] if k < len(r.explained_variance_ratio) else 0 
                      for r in pca_results]
        avg_evr = np.mean(evr_values) * 100
        
        # Labels and styling
        ax.set_title(f'PC{k+1} Δ ({avg_evr:.1f}% avg var)', fontsize=12)
        ax.set_xlabel('Layer')
        ax.set_ylabel('Score Difference (Inc - Cor)')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-0.5, n_layers - 0.5)
        
        # Only show legend on first plot
        if k == 0:
            ax.legend(loc='best', fontsize=8)
    
    # Hide unused subplots
    for k in range(n_pcs, n_rows * n_cols):
        row = k // n_cols
        col = k % n_cols
        axes[row, col].set_visible(False)
    
    plt.suptitle(f'PC Score Differences Across Layers - MMLU ({config.model})',
                fontsize=16, y=1.02)
    plt.tight_layout()
    
    if config.save_figures:
        save_path = Path(config.figure_dir) / "pc_differences.png"
        plt.savefig(save_path, dpi=config.figure_dpi, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


def plot_pc_auroc_evolution(pca_results: List[LayerPCAResult],
                           config: PCAAnalysisConfig):
    """
    Plot AUROC values for each PC across layers.
    """
    n_layers = len(pca_results)
    layers = np.arange(n_layers)
    n_pcs = config.n_pcs_to_plot
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create colormap
    colors = plt.cm.viridis(np.linspace(0, 1, n_pcs))
    
    for k in range(n_pcs):
        auroc_values = []
        for result in pca_results:
            if k < len(result.auroc_per_pc):
                auroc_values.append(result.auroc_per_pc[k])
            else:
                auroc_values.append(0.5)
        
        ax.plot(layers, auroc_values, color=colors[k], 
                linewidth=2, marker='o', markersize=4,
                label=f'PC{k+1}')
    
    # Add reference line at 0.5
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    
    ax.set_xlabel('Layer')
    ax.set_ylabel('AUROC')
    ax.set_title(f'PC Discriminative Power Across Layers - MMLU ({config.model})')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.5, n_layers - 0.5)
    ax.set_ylim(0.45, 1.05)
    
    plt.tight_layout()
    
    if config.save_figures:
        save_path = Path(config.figure_dir) / "pc_auroc_evolution.png"
        plt.savefig(save_path, dpi=config.figure_dpi, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


def plot_explained_variance_heatmap(pca_results: List[LayerPCAResult],
                                   config: PCAAnalysisConfig,
                                   n_components: int = 10):
    """
    Plot explained variance ratio as a heatmap across layers and components.
    """
    n_layers = len(pca_results)
    
    # Create matrix of explained variance ratios
    evr_matrix = np.zeros((n_components, n_layers))
    
    for layer_idx, result in enumerate(pca_results):
        n_comp_available = min(n_components, len(result.explained_variance_ratio))
        evr_matrix[:n_comp_available, layer_idx] = result.explained_variance_ratio[:n_comp_available]
    
    # Convert to percentage
    evr_matrix *= 100
    
    # Plot heatmap
    fig, ax = plt.subplots(figsize=(12, 6))
    
    sns.heatmap(evr_matrix, 
                cmap='YlOrRd',
                cbar_kws={'label': 'Explained Variance (%)'},
                xticklabels=range(n_layers),
                yticklabels=[f'PC{i+1}' for i in range(n_components)],
                ax=ax,
                fmt='.1f',
                annot=True if n_components <= 10 else False)
    
    ax.set_xlabel('Layer')
    ax.set_ylabel('Principal Component')
    ax.set_title(f'Explained Variance Ratio Across Layers - MMLU ({config.model})')
    
    plt.tight_layout()
    
    if config.save_figures:
        save_path = Path(config.figure_dir) / "explained_variance_heatmap.png"
        plt.savefig(save_path, dpi=config.figure_dpi, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()

# %% [markdown]
# ## 7. Subject-Specific Analysis

# %%
def analyze_subject_patterns(Z: np.ndarray,
                           metadata: pd.DataFrame,
                           pca_results: List[LayerPCAResult],
                           config: PCAAnalysisConfig,
                           top_n_subjects: int = 10):
    """
    Analyze PC patterns for different MMLU subjects.
    """
    # Get top subjects by count
    subject_counts = metadata['subject'].value_counts()
    top_subjects = subject_counts.head(top_n_subjects).index.tolist()
    
    # Filter to top subjects
    mask = metadata['subject'].isin(top_subjects)
    Z_filtered = Z[mask]
    metadata_filtered = metadata[mask]
    
    # Plot PC1 evolution for each subject
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(top_subjects)))
    
    for i, subject in enumerate(top_subjects):
        subject_mask = metadata_filtered['subject'] == subject
        subject_mean = Z_filtered[subject_mask, :, 0].mean(axis=0)  # PC1 only
        
        n_samples = subject_mask.sum()
        ax.plot(range(len(subject_mean)), subject_mean,
                color=colors[i], linewidth=2, 
                label=f'{subject} (n={n_samples})')
    
    ax.set_xlabel('Layer')
    ax.set_ylabel('PC1 Score')
    ax.set_title(f'PC1 Evolution by Subject - MMLU ({config.model})')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if config.save_figures:
        save_path = Path(config.figure_dir) / "subject_pc1_evolution.png"
        plt.savefig(save_path, dpi=config.figure_dpi, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()
    
    # Compute subject-specific accuracy by layer PC1 separation
    print("\nSubject-specific PC1 separation analysis:")
    
    results = []
    for subject in top_subjects:
        subject_mask = metadata_filtered['subject'] == subject
        subject_data = Z_filtered[subject_mask]
        subject_labels = metadata_filtered[subject_mask]['label'].values
        
        # Skip if too few samples or all same label
        if len(subject_labels) < 10 or len(np.unique(subject_labels)) < 2:
            continue
        
        # Compute AUROC for PC1 at each layer
        aurocs = []
        for layer in range(subject_data.shape[1]):
            try:
                auroc = roc_auc_score(subject_labels, subject_data[:, layer, 0])
                auroc = max(auroc, 1 - auroc)
            except:
                auroc = 0.5
            aurocs.append(auroc)
        
        best_layer = np.argmax(aurocs)
        results.append({
            'subject': subject,
            'n_samples': len(subject_labels),
            'accuracy': subject_labels.mean(),
            'best_layer': best_layer,
            'best_auroc': aurocs[best_layer],
            'mean_auroc': np.mean(aurocs)
        })
    
    results_df = pd.DataFrame(results).sort_values('mean_auroc', ascending=False)
    print(results_df)
    
    return results_df

# %% [markdown]
# ## 8. Main Analysis Pipeline

# %%
def run_full_analysis():
    """Execute the complete multi-layer PCA analysis pipeline."""
    
    print("="*60)
    print("MMLU Multi-Layer PCA Analysis")
    print("="*60)
    
    # Step 1: Load data
    store = load_mmlu_data_with_layers(CONFIG)
    store = extract_mmlu_metadata(store)
    
    # Step 2: Extract multi-layer states
    states, metadata = extract_multilayer_states(store, use_mean_states=True)
    labels = metadata['label'].values
    
    # Step 3: Perform layer-wise PCA
    pca_results = perform_layerwise_pca(states, labels, CONFIG)
    
    # Step 4: Aggregate PC scores
    Z = aggregate_pca_scores_across_layers(pca_results, CONFIG.n_components)
    
    # Step 5: Generate visualizations
    if CONFIG.plot_pc_evolution:
        print("\nPlotting PC evolution...")
        plot_pc_evolution(Z, labels, pca_results, metadata, CONFIG)
    
    if CONFIG.plot_pc_differences:
        print("\nPlotting PC differences...")
        plot_pc_differences(Z, labels, pca_results, CONFIG)
    
    if CONFIG.plot_auroc_evolution:
        print("\nPlotting PC AUROC evolution...")
        plot_pc_auroc_evolution(pca_results, CONFIG)
    
    print("\nPlotting explained variance heatmap...")
    plot_explained_variance_heatmap(pca_results, CONFIG)
    
    if CONFIG.plot_subject_analysis:
        print("\nAnalyzing subject-specific patterns...")
        subject_results = analyze_subject_patterns(Z, metadata, pca_results, CONFIG)
    
    return store, states, metadata, pca_results, Z


# Execute the analysis
if __name__ == "__main__":
    results = run_full_analysis()

# %% [markdown]
# ## 9. Summary Statistics

# %%
def compute_summary_statistics(pca_results: List[LayerPCAResult], 
                             Z: np.ndarray,
                             labels: np.ndarray):
    """
    Compute summary statistics for the PCA analysis.
    """
    print("\n" + "="*60)
    print("Summary Statistics")
    print("="*60)
    
    # 1. Overall explained variance by layer
    print("\nTotal explained variance (top 10 PCs) by layer:")
    for i, result in enumerate(pca_results):
        total_evr = result.explained_variance_ratio[:10].sum()
        print(f"  Layer {i}: {total_evr*100:.1f}%")
    
    # 2. Best discriminative PCs
    print("\nMost discriminative PCs (by average AUROC across layers):")
    n_pcs = min(10, Z.shape[2])
    avg_aurocs = []
    
    for pc_idx in range(n_pcs):
        aurocs = [r.auroc_per_pc[pc_idx] if pc_idx < len(r.auroc_per_pc) else 0.5 
                  for r in pca_results]
        avg_auroc = np.mean(aurocs)
        avg_aurocs.append((pc_idx, avg_auroc))
    
    avg_aurocs.sort(key=lambda x: x[1], reverse=True)
    for pc_idx, avg_auroc in avg_aurocs[:5]:
        print(f"  PC{pc_idx+1}: {avg_auroc:.3f}")
    
    # 3. Layer-wise separability
    print("\nLayer-wise separability (PC1-based t-statistic):")
    correct_mask = labels == 1
    incorrect_mask = labels == 0
    
    for layer in range(Z.shape[1]):
        t_stat, p_val = stats.ttest_ind(
            Z[correct_mask, layer, 0],  # PC1 for correct
            Z[incorrect_mask, layer, 0]  # PC1 for incorrect
        )
        print(f"  Layer {layer}: t={t_stat:.2f}, p={p_val:.2e}")


# Compute summary statistics
if 'pca_results' in locals():
    compute_summary_statistics(pca_results, Z, labels)

# %% [markdown]
# ## 10. Export Results

# %%
def export_results(store, states, metadata, pca_results, Z, config):
    """Export analysis results for future use."""
    
    export_dir = Path(config.figure_dir) / "exports"
    export_dir.mkdir(exist_ok=True)
    
    # Save PC scores
    np.save(export_dir / "pc_scores.npy", Z)
    
    # Save metadata
    metadata.to_csv(export_dir / "metadata.csv", index=False)
    
    # Save PCA parameters
    pca_params = []
    for result in pca_results:
        pca_params.append({
            'layer_idx': result.layer_idx,
            'n_components': result.pca.n_components_,
            'explained_variance_ratio': result.explained_variance_ratio.tolist(),
            'auroc_per_pc': result.auroc_per_pc.tolist()
        })
    
    with open(export_dir / "pca_parameters.json", "w") as f:
        json.dump(pca_params, f, indent=2)
    
    print(f"\nResults exported to: {export_dir}")
    
    return export_dir


# Export results if available
if 'store' in locals():
    export_dir = export_results(store, states, metadata, pca_results, Z, CONFIG)