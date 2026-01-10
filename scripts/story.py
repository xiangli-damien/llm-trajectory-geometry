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
# # Axis 2 Token Attribution：信号来自哪里？
#
# 你当前的核心目标是：**区分 correctness / hallucination 的信号来自哪里**。
#
# 本 notebook 会完成三类分析：
#
# ## (A) 统计：hallucination 与错误的关系
# - 产生 hallucination span 的样本里：多少是错误？多少是正确？
# - 错误样本里：多少是“没有 hallucination span”的错误（non-hall error）？
#
# ## (B) Answer span vs Reasoning span：错误 vs 正确的分布对比
# - 在**同一批样本（建议：都有 answer span 且 reasoning span 非空）**上
# - 分别用 answer-only、reasoning-only 计算 trajectory metrics
# - 对比 Correct vs Incorrect 的分布，并给 AUROC 作为摘要
#
# ## (C) Hallucination attribution（最关键）
# - 只在 **Incorrect & has_hall** 样本子集上（同一 response 内）
# - 比较 hall span vs non-hall span 的 metric
# - 并用 correct(full) 做参照，判断“偏离”主要来自哪个 span
#
# > 注意：为了避免 confound，(C) 的核心是**同一样本内部 hall vs non-hall 的 paired 对比**，
# > 而不是把不同子集混在一起比较。

# %% [markdown]
# ## 0. Imports & Environment

# %%
import sys
sys.path.insert(0, "..")  # 让你能 import ltg（按你当前项目结构）

from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Iterable

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

# seaborn 只用于更舒服的可视化（没有也不影响主逻辑）
try:
    import seaborn as sns
    _HAS_SNS = True
except Exception:
    sns = None
    _HAS_SNS = False

from tqdm import tqdm

from sklearn.metrics import roc_auc_score, roc_curve

from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ---- ltg imports ----
try:
    from ltg.analysis.io import RunStore
    from ltg.analysis.types import FilterSpec, MetricDirection
    from ltg.analysis.states.token_store import TokenStore
    from ltg.analysis.spans.types import SpanSet
    from ltg.analysis.spans.parse import parse_span, parse_span_list
    from ltg.analysis.spans.variants import SpanVariantSpec, build_variant_spanset
    from ltg.analysis.states.aggregate import aggregate_mean_over_spanset
    from ltg.analysis.metrics.axis1_cache import compute_cache
    from ltg.analysis.metrics.axis1_metrics import scalar_metrics_from_cache
except Exception as e:
    raise ImportError(
        "无法 import ltg。请确认你在项目根目录/或已正确设置 sys.path，并且 ltg 可用。\n"
        f"原始错误：{repr(e)}"
    ) from e

# %% [markdown]
# ## 1. 配置区（你只需要改这里）

# %%
# ============== 核心配置 ==============
RUN_DIR = "../storage/runs/run_20251217_064837_m1_d7"
MODEL = "Qwen2-7B-Instruct"

# 你说有两个数据集：这里允许你一次跑多个（比如 gsm8k / belebele）
# 如果只跑一个，把列表改成 ["gsm8k"] 即可
DATASETS = ["gsm8k"]  # e.g. ["gsm8k", "belebele"]
LANGUAGE = "en"

LABEL_COL = "is_correct"  # correctness label (0/1)

# Span columns（如果你的 dataset 不一样，在这里改）
ANSWER_COL = "answer_span_tok"
HALL_COL = "hallucination_spans_tok"

# Span parse config
INCLUSIVE_END = False  # 按你的代码习惯：end 是 exclusive

# 数值稳定性
EPS = 1e-12
DISP_MIN = 1e-6
ANG_MIN = 1e-3

# 输出目录
OUT_ROOT = Path("./axis2_outputs")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# 分析用 metrics（尽量覆盖你关心的 Axis1 primitives & CoE family）
# 注意：最终可用 metrics 以 scalar_metrics_from_cache 实际返回为准（会自动过滤）
REQUESTED_METRICS = [
    "z_mag", "z_ang", "path_length", "efficiency",
    "mean_step_mag", "mean_step_ang",
    "coe_r", "coe_c",
    "orth_ratio",
    "curvature_mean", "curvature_mean_scaled",
    "norm_cv", "norm_drift_signed",
    "state_angle_pi_mean", "turn_angle_pi_mean",
    "backtrack_frac", "backtrack_ratio",
    "radial_signed_ratio", "tangential_ratio",
    "ndr"
]

# 需要计算的 span variants（ltg 内部 build_variant_spanset 支持哪些，以你项目为准）
# 我们默认：full / answer / before_answer(=reasoning) / hall / non_hall
VARIANTS = [
    "full",
    "answer",
    "before_answer",  # reasoning prefix (tokens before answer span)
    "hall",
    "non_hall",
]

print("Config:")
print(f"  RUN_DIR = {RUN_DIR}")
print(f"  MODEL   = {MODEL}")
print(f"  DATASETS= {DATASETS}")
print(f"  LANG    = {LANGUAGE}")
print(f"  LABEL   = {LABEL_COL}")
print(f"  ANSWER_COL = {ANSWER_COL}")
print(f"  HALL_COL   = {HALL_COL}")
print(f"  VARIANTS   = {VARIANTS}")
print(f"  OUT_ROOT   = {OUT_ROOT.resolve()}")

# %% [markdown]
# ## 2. 工具函数：span 解析、variant 聚合、metrics 计算

# %%
@dataclass
class ParsedSpans:
    """每个样本解析出来的 spans（可能为 None）"""
    answer: List[Optional[SpanSet]]
    hall: List[Optional[SpanSet]]

    @property
    def n(self) -> int:
        return len(self.answer)

    def has_answer_mask(self) -> np.ndarray:
        return np.array([s is not None for s in self.answer], dtype=bool)

    def has_hall_mask(self) -> np.ndarray:
        return np.array([s is not None for s in self.hall], dtype=bool)


def parse_all_spans(
    df: pd.DataFrame,
    *,
    inclusive_end: bool,
    answer_col: str,
    hall_col: str,
) -> ParsedSpans:
    """
    解析 answer span / hallucination span(s)
    - answer_col: 单段 span（通常是 "start:end"）
    - hall_col: 多段 span list（通常是 "s1:e1;s2:e2;..." 或类似格式，取决于 parse_span_list 实现）
    """
    answers: List[Optional[SpanSet]] = []
    halls: List[Optional[SpanSet]] = []

    for _, row in df.iterrows():
        # answer span
        answer_raw = row.get(answer_col, None)
        answer_ss: Optional[SpanSet] = None
        if answer_raw is not None and pd.notna(answer_raw):
            parsed = parse_span(answer_raw, inclusive_end)
            if parsed is not None:
                answer_ss = SpanSet([parsed])
        answers.append(answer_ss)

        # hallucination spans
        hall_raw = row.get(hall_col, None)
        hall_ss: Optional[SpanSet] = None
        if hall_raw is not None and pd.notna(hall_raw):
            hall_ss = parse_span_list(hall_raw, inclusive_end)
            if hall_ss is not None and hall_ss.is_empty():
                hall_ss = None
        halls.append(hall_ss)

    return ParsedSpans(answer=answers, hall=halls)


@dataclass
class VariantResult:
    """
    一个 span variant 的结果：
    - metric_scores: 每个 metric -> length n_samples 的数组（未计算/无效为 NaN）
    - valid_mask: 该 variant 对应的 span 非空且成功聚合的样本
    - token_counts: 该 variant 实际聚合 token 数（无效为 0）
    """
    name: str
    metric_scores: Dict[str, np.ndarray]
    valid_mask: np.ndarray
    token_counts: np.ndarray


def _compute_spanmean_states_for_variant(
    *,
    token_store: TokenStore,
    sample_indices: np.ndarray,
    row_indices: np.ndarray,
    token_lengths: np.ndarray,
    spans: ParsedSpans,
    variant_name: str,
    show_progress: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    对给定样本集合 sample_indices，计算某个 variant 的 span-mean layer trajectory：
      states: (n_valid, n_layers, hidden_dim)
      valid_sample_indices: (n_valid,) 这些是原始 sample index（对齐 labels / df）
      token_counts: (n_valid,) 每个样本聚合的 token 数
    """
    variant_spec = SpanVariantSpec(variant_name, variant_name)

    states_list: List[np.ndarray] = []
    valid_idx_list: List[int] = []
    token_count_list: List[int] = []

    it = sample_indices
    if show_progress:
        it = tqdm(sample_indices, desc=f"Aggregate[{variant_name}]", total=len(sample_indices))

    for i in it:
        row = int(row_indices[i])
        tlen = int(token_lengths[i])

        answer_ss = spans.answer[i]
        hall_ss = spans.hall[i]

        # build spanset for this variant
        spanset = build_variant_spanset(
            variant_spec,
            tlen,
            answer_ss,
            hall_ss,
        )
        if spanset is None or spanset.is_empty():
            continue

        mean_state, count = aggregate_mean_over_spanset(token_store, row, spanset)
        # mean_state shape: (n_layers, hidden_dim), count: number of tokens aggregated

        if count is None or int(count) <= 0:
            continue
        if np.any(np.isnan(mean_state)):
            continue

        states_list.append(mean_state.astype(np.float32, copy=False))
        valid_idx_list.append(int(i))
        token_count_list.append(int(count))

    if len(states_list) == 0:
        # 返回空
        return (
            np.zeros((0, token_store.n_layers, token_store.hidden_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )

    states = np.stack(states_list, axis=0)
    valid_sample_indices = np.array(valid_idx_list, dtype=np.int64)
    token_counts = np.array(token_count_list, dtype=np.int64)
    return states, valid_sample_indices, token_counts


def _compute_metrics_from_states(
    states: np.ndarray,
    *,
    eps: float,
    disp_min: float,
    ang_min: float,
) -> Tuple[Dict[str, np.ndarray], Dict[str, MetricDirection]]:
    """
    用 Axis1 的 compute_cache + scalar_metrics_from_cache 计算 metrics。
    输入 states: (n_samples, n_layers, hidden_dim)
    """
    if states.shape[0] < 2:
        return {}, {}

    C = compute_cache(states, eps=eps)
    scores, directions = scalar_metrics_from_cache(C, eps=eps, disp_min=disp_min, ang_min=ang_min)
    return scores, directions


def compute_variant_result(
    *,
    token_store: TokenStore,
    n_samples: int,
    row_indices: np.ndarray,
    token_lengths: np.ndarray,
    spans: ParsedSpans,
    variant_name: str,
    sample_indices: Optional[np.ndarray] = None,
    requested_metrics: Optional[List[str]] = None,
    eps: float = EPS,
    disp_min: float = DISP_MIN,
    ang_min: float = ANG_MIN,
    show_progress: bool = True,
) -> Tuple[VariantResult, Dict[str, MetricDirection]]:
    """
    计算某个 variant 的 metric 分数（对齐到全体 n_samples）。
    sample_indices:
      - None -> 全体样本
      - 否则 -> 只在子集上聚合（其它样本 NaN/0）
    返回：
      VariantResult, metric_directions（只在第一次算时需要保存）
    """
    if sample_indices is None:
        sample_indices = np.arange(n_samples, dtype=np.int64)

    states, valid_idx, tok_counts = _compute_spanmean_states_for_variant(
        token_store=token_store,
        sample_indices=sample_indices,
        row_indices=row_indices,
        token_lengths=token_lengths,
        spans=spans,
        variant_name=variant_name,
        show_progress=show_progress,
    )

    scores, directions = _compute_metrics_from_states(states, eps=eps, disp_min=disp_min, ang_min=ang_min)

    # 过滤 metrics：只保留 requested_metrics 里有的（或 None 表示全保留）
    if requested_metrics is not None and len(requested_metrics) > 0:
        scores = {k: v for k, v in scores.items() if k in requested_metrics}

    # 对齐回全体 n_samples
    metric_scores_full: Dict[str, np.ndarray] = {}
    valid_mask = np.zeros((n_samples,), dtype=bool)
    token_counts_full = np.zeros((n_samples,), dtype=np.int64)

    valid_mask[valid_idx] = True
    token_counts_full[valid_idx] = tok_counts

    for mname, arr in scores.items():
        full = np.full((n_samples,), np.nan, dtype=np.float32)
        full[valid_idx] = arr.astype(np.float32, copy=False)
        metric_scores_full[mname] = full

    return VariantResult(
        name=variant_name,
        metric_scores=metric_scores_full,
        valid_mask=valid_mask,
        token_counts=token_counts_full,
    ), directions


def _flip_if_lower_better(x: np.ndarray, direction: MetricDirection) -> np.ndarray:
    if direction == MetricDirection.LOWER_BETTER:
        return -x
    return x


def compute_auroc(
    scores: np.ndarray,
    labels: np.ndarray,
    direction: MetricDirection,
    subset_mask: Optional[np.ndarray] = None,
) -> Optional[float]:
    """
    在 subset_mask 上计算 AUROC（自动过滤 NaN；自动按 direction 翻转）。
    labels: 1=correct, 0=incorrect（按你 RunStore 的 label_col）
    """
    if subset_mask is None:
        subset_mask = np.ones_like(labels, dtype=bool)

    x = scores[subset_mask]
    y = labels[subset_mask]

    valid = np.isfinite(x)
    x = x[valid]
    y = y[valid]

    if x.size < 10:
        return None
    if np.unique(y).size < 2:
        return None

    x = _flip_if_lower_better(x, direction)

    try:
        return float(roc_auc_score(y, x))
    except Exception:
        return None


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_fig(fig, path: Path, dpi: int = 160) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# %% [markdown]
# ## 3. 主流程：对每个 dataset 加载 + 解析 spans + 统计 + 计算 metrics

# %%
@dataclass
class DatasetBundle:
    dataset: str
    store: RunStore
    token_store: TokenStore
    analysis_df: pd.DataFrame
    labels: np.ndarray
    token_lengths: np.ndarray
    row_indices: np.ndarray
    spans: ParsedSpans


def load_dataset_bundle(dataset: str) -> DatasetBundle:
    filter_spec = FilterSpec(require_in_zarr=True, verbose=True)

    store = RunStore.open(
        run_dir=RUN_DIR,
        model=MODEL,
        dataset=dataset,
        language=LANGUAGE,
        filter_spec=filter_spec,
        label_col=LABEL_COL,
    )

    analysis_df = store.analysis_df
    token_store = store.get_token_store()

    spans = parse_all_spans(
        analysis_df,
        inclusive_end=INCLUSIVE_END,
        answer_col=ANSWER_COL,
        hall_col=HALL_COL,
    )

    bundle = DatasetBundle(
        dataset=dataset,
        store=store,
        token_store=token_store,
        analysis_df=analysis_df,
        labels=store.labels.astype(int),
        token_lengths=store.token_lengths.astype(int),
        row_indices=store.row_indices.astype(int),
        spans=spans,
    )
    return bundle


# %%
bundles: Dict[str, DatasetBundle] = {}
for d in DATASETS:
    print("=" * 80)
    print(f"Loading dataset: {d}")
    bundle = load_dataset_bundle(d)
    bundles[d] = bundle

    info = bundle.store.info
    print(f"Loaded {info.n_samples} samples")
    print(f"  Correct:   {info.n_correct}")
    print(f"  Incorrect: {info.n_incorrect}")
    print(f"  Accuracy:  {info.accuracy:.2%}")
    print(f"  Layers: {info.n_layers}, Hidden dim: {info.hidden_dim}")

    print("\nanalysis_df columns (head):")
    print(list(bundle.analysis_df.columns)[:40])

# %% [markdown]
# ## 4. (A) 统计：hallucination presence 与错误的关系
#
# 你关心两句话：
# 1) “产生幻觉的样本有多少是错误的？” → `has_hall & incorrect`
# 2) “有多少错误的是没有幻觉的？” → `incorrect & ~has_hall`

# %%
def hallucination_count_table(bundle: DatasetBundle) -> pd.DataFrame:
    y = bundle.labels
    correct = y == 1
    incorrect = y == 0

    has_hall = bundle.spans.has_hall_mask()
    has_answer = bundle.spans.has_answer_mask()

    # confusion-like counts
    rows = []

    def add(name: str, mask: np.ndarray):
        rows.append({
            "name": name,
            "n": int(mask.sum()),
            "pct_of_all": float(mask.mean() * 100.0),
        })

    add("ALL", np.ones_like(y, dtype=bool))
    add("Correct", correct)
    add("Incorrect", incorrect)

    add("HasHall", has_hall)
    add("HasHall & Incorrect", has_hall & incorrect)
    add("HasHall & Correct", has_hall & correct)

    add("NoHall", ~has_hall)
    add("NoHall & Incorrect (non-hall error)", (~has_hall) & incorrect)
    add("NoHall & Correct", (~has_hall) & correct)

    add("HasAnswer", has_answer)
    add("HasAnswer & Incorrect", has_answer & incorrect)
    add("HasAnswer & Correct", has_answer & correct)

    df = pd.DataFrame(rows)
    return df


# %%
for d, b in bundles.items():
    print("=" * 80)
    print(f"[{d}] Hallucination / Correctness counts")
    df_counts = hallucination_count_table(b)
    print(df_counts.to_string(index=False))

    out_dir = ensure_dir(OUT_ROOT / d)
    df_counts.to_csv(out_dir / "counts_hall_correctness.csv", index=False)
    print(f"Saved: {out_dir / 'counts_hall_correctness.csv'}")

# %% [markdown]
# ## 5. 计算 span-mean trajectory metrics（按 variant）
#
# 为了避免内存爆炸，我们**逐个 variant 计算**，只保存最终每个 metric 的 (n_samples,) 数组。
#
# 你要的核心 variants：
# - `full`
# - `answer`
# - `before_answer`（reasoning）
# - `hall`
# - `non_hall`

# %%
@dataclass
class VariantPack:
    """一个 dataset 下所有 variants 的结果包"""
    variant_results: Dict[str, VariantResult]
    metric_directions: Dict[str, MetricDirection]


def compute_all_variants(bundle: DatasetBundle) -> VariantPack:
    n = bundle.store.info.n_samples

    variant_results: Dict[str, VariantResult] = {}
    metric_directions: Dict[str, MetricDirection] = {}

    for v in VARIANTS:
        print(f"\n[{bundle.dataset}] Computing variant = {v}")
        vr, directions = compute_variant_result(
            token_store=bundle.token_store,
            n_samples=n,
            row_indices=bundle.row_indices,
            token_lengths=bundle.token_lengths,
            spans=bundle.spans,
            variant_name=v,
            sample_indices=None,  # 全体样本
            requested_metrics=None,  # 先全部算出来，再过滤
            eps=EPS,
            disp_min=DISP_MIN,
            ang_min=ANG_MIN,
            show_progress=True,
        )
        variant_results[v] = vr

        # directions 只需要记录一次
        if not metric_directions:
            metric_directions = directions

        # 打印概况
        n_valid = int(vr.valid_mask.sum())
        mean_tok = float(vr.token_counts[vr.valid_mask].mean()) if n_valid > 0 else 0.0
        print(f"  valid: {n_valid}/{n} ({n_valid/n*100:.1f}%) | mean token count: {mean_tok:.1f}")

    return VariantPack(variant_results=variant_results, metric_directions=metric_directions)


# %%
variant_packs: Dict[str, VariantPack] = {}
for d, b in bundles.items():
    print("=" * 80)
    print(f"Compute variants for dataset: {d}")
    vp = compute_all_variants(b)
    variant_packs[d] = vp

    # 把 directions 保存下来方便查
    out_dir = ensure_dir(OUT_ROOT / d)
    dir_df = pd.DataFrame([
        {"metric": k, "direction": v.value} for k, v in vp.metric_directions.items()
    ]).sort_values("metric")
    dir_df.to_csv(out_dir / "metric_directions.csv", index=False)
    print(f"Saved: {out_dir / 'metric_directions.csv'}")

# %% [markdown]
# ## 6. (可选) Axis2 Q0/Q1：Length confound + length-matched evaluation
#
# 你如果只关心 span attribution，可以跳过这一节。
#
# 这里做两件事：
# - 直接用 token length T 做 AUROC
# - 做 length-matched：对每个 incorrect 样本匹配一个 token length 最近的 correct（不放回），然后在该子集上计算 AUROC

# %%
def build_length_matched_subset(
    token_lengths: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """
    为每个 incorrect 样本匹配一个 token length 最近的 correct 样本（without replacement）。
    返回子集 mask（balanced: 2K）
    """
    correct_idx = np.where(labels == 1)[0].tolist()
    incorrect_idx = np.where(labels == 0)[0].tolist()

    # 用 list 维护未匹配的 correct
    # 为了更快，按 length 排序
    correct_idx_sorted = sorted(correct_idx, key=lambda i: token_lengths[i])
    correct_lengths_sorted = [token_lengths[i] for i in correct_idx_sorted]

    import bisect

    matched_correct = []
    matched_incorrect = []

    for i in incorrect_idx:
        if len(correct_idx_sorted) == 0:
            break

        t = token_lengths[i]
        pos = bisect.bisect_left(correct_lengths_sorted, t)
        # 候选：pos-1 和 pos
        cand = []
        if pos - 1 >= 0:
            cand.append(pos - 1)
        if pos < len(correct_idx_sorted):
            cand.append(pos)

        # 找最小 |ΔT|
        best_j = None
        best_delta = None
        for p in cand:
            j = correct_idx_sorted[p]
            delta = abs(token_lengths[j] - t)
            if best_delta is None or delta < best_delta:
                best_delta = delta
                best_j = p

        # 记录 matched pair
        matched_correct.append(correct_idx_sorted[best_j])
        matched_incorrect.append(i)

        # remove best_j (without replacement)
        correct_idx_sorted.pop(best_j)
        correct_lengths_sorted.pop(best_j)

    subset = np.zeros_like(labels, dtype=bool)
    subset[matched_correct] = True
    subset[matched_incorrect] = True
    return subset


# %%
for d, b in bundles.items():
    print("=" * 80)
    print(f"[{d}] Length confound analysis")

    y = b.labels
    T = b.token_lengths.astype(float)

    # raw AUROC of length
    auroc_len_raw = compute_auroc(
        scores=T,
        labels=y,
        direction=MetricDirection.HIGHER_BETTER,  # length 越长越“可能错误”不一定，但 AUROC 不关心方向；这里默认 higher->more correct 不合理
    )
    # 注意：AUROC 的方向要与 labels=1(correct) 对齐，length 可能是 "越长越错"
    # 所以我们把 length 当成 score 时，最好用 max(auroc, 1-auroc) 作为“可分性”
    if auroc_len_raw is not None:
        separability = max(auroc_len_raw, 1 - auroc_len_raw)
        print(f"  Raw AUROC(length -> correct) = {auroc_len_raw:.3f} | separability={separability:.3f}")

    subset_mask = build_length_matched_subset(b.token_lengths, y)
    print(f"  length-matched subset size: {int(subset_mask.sum())} (balanced pairs)")

    auroc_len_matched = compute_auroc(
        scores=T,
        labels=y,
        direction=MetricDirection.HIGHER_BETTER,
        subset_mask=subset_mask,
    )
    if auroc_len_matched is not None:
        separability_m = max(auroc_len_matched, 1 - auroc_len_matched)
        print(f"  Matched AUROC(length -> correct) = {auroc_len_matched:.3f} | separability={separability_m:.3f}")

    # 也可以对 full span 的某些 metric 做 matched AUROC 对比（以 z_mag 为例）
    vp = variant_packs[d]
    if "full" in vp.variant_results:
        vr_full = vp.variant_results["full"]
        if "orth_ratio" in vr_full.metric_scores and "orth_ratio" in vp.metric_directions:
            auroc_orth_raw = compute_auroc(
                scores=vr_full.metric_scores["orth_ratio"],
                labels=y,
                direction=vp.metric_directions["orth_ratio"],
            )
            auroc_orth_matched = compute_auroc(
                scores=vr_full.metric_scores["orth_ratio"],
                labels=y,
                direction=vp.metric_directions["orth_ratio"],
                subset_mask=subset_mask,
            )
            print(f"  orth_ratio raw AUROC={auroc_orth_raw} | matched AUROC={auroc_orth_matched}")

# %% [markdown]
# ## 7. (B) Answer span vs Reasoning span：Correct vs Incorrect 分布 + AUROC
#
# 你要求的是：
# - **用 answer span 和 reasoning span 的错误样本和正确样本比**，分布图什么样？
#
# 关键点：为了公平，建议在同一样本集合上比较（避免样本集不同带来的 confound）。
#
# 我们定义一个“可比较子集”：
# - `has_answer_span == True`
# - `answer variant valid == True`
# - `before_answer (reasoning) valid == True`
#
# 然后：
# - 同一批样本：对比 answer-only vs reasoning-only 在 Correct/Incorrect 间的分布
# - 并给 AUROC：Answer vs Reasoning 哪个更能区分 Correct/Incorrect？

# %%
def build_answer_reasoning_subset(bundle: DatasetBundle, vp: VariantPack) -> np.ndarray:
    has_answer = bundle.spans.has_answer_mask()
    mask = has_answer.copy()

    # answer valid
    if "answer" in vp.variant_results:
        mask &= vp.variant_results["answer"].valid_mask
    else:
        mask &= False

    # reasoning valid
    if "before_answer" in vp.variant_results:
        mask &= vp.variant_results["before_answer"].valid_mask
    else:
        mask &= False

    return mask


def auroc_table_for_variants(
    *,
    bundle: DatasetBundle,
    vp: VariantPack,
    subset_mask: np.ndarray,
    variants: List[str],
    requested_metrics: List[str],
) -> pd.DataFrame:
    rows = []
    y = bundle.labels

    for m in requested_metrics:
        if m not in vp.metric_directions:
            continue
        direction = vp.metric_directions[m]

        row = {"metric": m, "direction": direction.value}
        for v in variants:
            if v not in vp.variant_results:
                row[f"auroc_{v}"] = np.nan
                continue
            vr = vp.variant_results[v]
            if m not in vr.metric_scores:
                row[f"auroc_{v}"] = np.nan
                continue

            au = compute_auroc(
                scores=vr.metric_scores[m],
                labels=y,
                direction=direction,
                subset_mask=subset_mask & vr.valid_mask,
            )
            row[f"auroc_{v}"] = au if au is not None else np.nan

        rows.append(row)

    df = pd.DataFrame(rows)
    return df.sort_values(by=[f"auroc_{variants[0]}"], ascending=False, na_position="last")


def plot_answer_reasoning_distributions(
    *,
    bundle: DatasetBundle,
    vp: VariantPack,
    subset_mask: np.ndarray,
    metrics: List[str],
    out_dir: Path,
    max_metrics: int = 9,
):
    y = bundle.labels
    correct = (y == 1) & subset_mask
    incorrect = (y == 0) & subset_mask

    metrics = [m for m in metrics if m in vp.metric_directions]
    metrics = metrics[:max_metrics]

    # 每个 metric 一张图：左 answer，右 reasoning；每个里面 correct vs incorrect
    for m in metrics:
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))

        for ax, v, title in [
            (axes[0], "answer", "Answer span"),
            (axes[1], "before_answer", "Reasoning span (before_answer)"),
        ]:
            if v not in vp.variant_results:
                ax.set_title(f"{title} (missing variant)")
                ax.axis("off")
                continue

            vr = vp.variant_results[v]
            if m not in vr.metric_scores:
                ax.set_title(f"{title} (missing metric {m})")
                ax.axis("off")
                continue

            s = vr.metric_scores[m]
            # 过滤 NaN
            cvals = s[correct & np.isfinite(s)]
            ivals = s[incorrect & np.isfinite(s)]

            if len(cvals) < 5 or len(ivals) < 5:
                ax.set_title(f"{title} (too few valid)")
                ax.axis("off")
                continue

            ax.hist(cvals, bins=30, density=True, alpha=0.5, label=f"Correct (n={len(cvals)})")
            ax.hist(ivals, bins=30, density=True, alpha=0.5, label=f"Incorrect (n={len(ivals)})")
            ax.axvline(np.mean(cvals), linestyle="--")
            ax.axvline(np.mean(ivals), linestyle="--")

            ax.set_title(f"{title} | metric={m}")
            ax.set_xlabel(m)
            ax.set_ylabel("Density")
            ax.legend(fontsize=9)

        fig.suptitle(f"[{bundle.dataset}] Answer vs Reasoning distributions: {m}", fontsize=12)
        save_fig(fig, out_dir / f"dist_answer_vs_reasoning__{m}.png")


# %%
for d, b in bundles.items():
    print("=" * 80)
    print(f"[{d}] Answer vs Reasoning analysis")

    vp = variant_packs[d]
    out_dir = ensure_dir(OUT_ROOT / d / "answer_reasoning")

    subset_ar = build_answer_reasoning_subset(b, vp)
    print(f"  subset_ar size: {int(subset_ar.sum())} / {b.store.info.n_samples}")

    if subset_ar.sum() < 20:
        print("  Too few samples with valid answer+reasoning spans; skip.")
        continue

    # AUROC table（在同一 subset 上，比较 answer vs reasoning）
    variants_cmp = ["answer", "before_answer"]
    au_df = auroc_table_for_variants(
        bundle=b,
        vp=vp,
        subset_mask=subset_ar,
        variants=variants_cmp,
        requested_metrics=REQUESTED_METRICS,
    )
    au_df.to_csv(out_dir / "auroc_answer_vs_reasoning.csv", index=False)
    print(f"  Saved: {out_dir / 'auroc_answer_vs_reasoning.csv'}")
    print(au_df.head(100).round(3).to_string(index=False))

    # 分布图
    plot_answer_reasoning_distributions(
        bundle=b,
        vp=vp,
        subset_mask=subset_ar,
        metrics=REQUESTED_METRICS,
        out_dir=out_dir,
        max_metrics=9,
    )
    print(f"  Saved plots under: {out_dir}")

# %% [markdown]
# ## 8. (C) Hallucination attribution：hall span vs non-hall span（同一 response 内）
#
# 你要求的对比是：
# - **hallucination 样本 vs correct 样本**
# - 在 hallucination 样本中进一步看：
#   - hallucination span（hall）
#   - non-hallucination span（non_hall）
# - 再加上 correct(full) 做 baseline
#
# 最关键是：**同一 response 内 hall vs non-hall 的 paired 对比**，
# 因为这样不会被长度、样本难度等 confound 混进去。
#
# 我们用的集合：
# - `incorrect_with_hall_mask = (label==0) & has_hall`
# - `paired_mask = incorrect_with_hall_mask & hall_valid & non_hall_valid`
#
# Baseline correct：
# - `correct_full_mask = (label==1) & full_valid`

# %%
def build_hall_paired_subset(bundle: DatasetBundle, vp: VariantPack) -> np.ndarray:
    y = bundle.labels
    incorrect = (y == 0)
    has_hall = bundle.spans.has_hall_mask()

    mask = incorrect & has_hall

    # 需要 hall & non_hall 都 valid
    if "hall" in vp.variant_results:
        mask &= vp.variant_results["hall"].valid_mask
    else:
        mask &= False

    if "non_hall" in vp.variant_results:
        mask &= vp.variant_results["non_hall"].valid_mask
    else:
        mask &= False

    return mask


def get_correct_full_mask(bundle: DatasetBundle, vp: VariantPack) -> np.ndarray:
    y = bundle.labels
    correct = (y == 1)
    if "full" not in vp.variant_results:
        return np.zeros_like(y, dtype=bool)
    return correct & vp.variant_results["full"].valid_mask


def hallucination_attribution_table(
    *,
    bundle: DatasetBundle,
    vp: VariantPack,
    paired_mask: np.ndarray,
    correct_full_mask: np.ndarray,
    metrics: List[str],
) -> pd.DataFrame:
    """
    输出每个 metric 的核心统计：
    - Correct(full) vs HallSpan：差异/显著性/效应量
    - Correct(full) vs NonHallSpan：差异/显著性/效应量
    - Paired abnormality：hall 是否更偏离 correct（% + Wilcoxon）
    """
    rows = []

    vr_full = vp.variant_results.get("full", None)
    vr_hall = vp.variant_results.get("hall", None)
    vr_nonhall = vp.variant_results.get("non_hall", None)

    if vr_full is None or vr_hall is None or vr_nonhall is None:
        return pd.DataFrame()

    for m in metrics:
        if m not in vr_full.metric_scores or m not in vr_hall.metric_scores or m not in vr_nonhall.metric_scores:
            continue

        cvals = vr_full.metric_scores[m][correct_full_mask]
        hvals = vr_hall.metric_scores[m][paired_mask]
        nhvals = vr_nonhall.metric_scores[m][paired_mask]

        cvals = cvals[np.isfinite(cvals)]
        hvals = hvals[np.isfinite(hvals)]
        nhvals = nhvals[np.isfinite(nhvals)]

        if len(cvals) < 20 or len(hvals) < 20 or len(nhvals) < 20:
            continue

        # baseline stats
        c_mean = float(np.mean(cvals))
        c_std = float(np.std(cvals, ddof=1)) + EPS

        # effect size: Cohen's d（这里用 mean(hall) - mean(correct)）
        def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
            # a vs b
            na, nb = len(a), len(b)
            sa = np.var(a, ddof=1)
            sb = np.var(b, ddof=1)
            pooled = np.sqrt(((na - 1) * sa + (nb - 1) * sb) / (na + nb - 2) + EPS)
            return float((np.mean(a) - np.mean(b)) / pooled)

        # 两样本检验（Mann-Whitney 更稳健）
        _, p_h = stats.mannwhitneyu(cvals, hvals, alternative="two-sided")
        _, p_nh = stats.mannwhitneyu(cvals, nhvals, alternative="two-sided")

        d_h = cohen_d(hvals, cvals)
        d_nh = cohen_d(nhvals, cvals)

        # paired abnormality（关键）：|x - mean(correct)| / std(correct)
        # 同一 response：hall_abn vs nonhall_abn
        # 注意 paired_mask 保证 hall/non_hall 都存在，但仍需再次按 finite 对齐
        hall_all = vr_hall.metric_scores[m][paired_mask]
        nonhall_all = vr_nonhall.metric_scores[m][paired_mask]
        finite_pair = np.isfinite(hall_all) & np.isfinite(nonhall_all)
        hall_all = hall_all[finite_pair]
        nonhall_all = nonhall_all[finite_pair]

        hall_abn = np.abs(hall_all - c_mean) / c_std
        nonhall_abn = np.abs(nonhall_all - c_mean) / c_std
        diff = hall_abn - nonhall_abn

        # Wilcoxon（paired）
        try:
            _, p_w = stats.wilcoxon(hall_abn, nonhall_abn)
        except Exception:
            p_w = 1.0

        rows.append({
            "metric": m,
            "n_correct_full": int(len(cvals)),
            "n_paired": int(len(hall_abn)),
            "correct_mean": c_mean,
            "correct_std": c_std,
            "hall_mean": float(np.mean(hvals)),
            "nonhall_mean": float(np.mean(nhvals)),
            "hall_minus_correct": float(np.mean(hvals) - np.mean(cvals)),
            "nonhall_minus_correct": float(np.mean(nhvals) - np.mean(cvals)),
            "mw_p_correct_vs_hall": float(p_h),
            "mw_p_correct_vs_nonhall": float(p_nh),
            "cohen_d_hall_vs_correct": float(d_h),
            "cohen_d_nonhall_vs_correct": float(d_nh),
            "hall_abn_mean": float(np.mean(hall_abn)),
            "nonhall_abn_mean": float(np.mean(nonhall_abn)),
            "abn_diff_mean": float(np.mean(diff)),
            "pct_hall_more_abnormal": float(np.mean(diff > 0) * 100.0),
            "wilcoxon_p_hall_vs_nonhall_abn": float(p_w),
        })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("pct_hall_more_abnormal", ascending=False)
    return df


def plot_hall_nonhall_vs_correct_distribution(
    *,
    bundle: DatasetBundle,
    vp: VariantPack,
    paired_mask: np.ndarray,
    correct_full_mask: np.ndarray,
    metrics: List[str],
    out_dir: Path,
    max_metrics: int = 9,
):
    vr_full = vp.variant_results["full"]
    vr_hall = vp.variant_results["hall"]
    vr_nonhall = vp.variant_results["non_hall"]

    metrics = [m for m in metrics if (m in vr_full.metric_scores and m in vr_hall.metric_scores and m in vr_nonhall.metric_scores)]
    metrics = metrics[:max_metrics]

    for m in metrics:
        cvals = vr_full.metric_scores[m][correct_full_mask]
        hvals = vr_hall.metric_scores[m][paired_mask]
        nhvals = vr_nonhall.metric_scores[m][paired_mask]

        cvals = cvals[np.isfinite(cvals)]
        hvals = hvals[np.isfinite(hvals)]
        nhvals = nhvals[np.isfinite(nhvals)]

        if len(cvals) < 20 or len(hvals) < 20 or len(nhvals) < 20:
            continue

        fig, ax = plt.subplots(1, 1, figsize=(9, 4))

        ax.hist(cvals, bins=35, density=True, alpha=0.45, label=f"Correct(full) n={len(cvals)}")
        ax.hist(nhvals, bins=35, density=True, alpha=0.45, label=f"Incorrect(non-hall) n={len(nhvals)}")
        ax.hist(hvals, bins=35, density=True, alpha=0.45, label=f"Incorrect(hall) n={len(hvals)}")

        ax.axvline(np.mean(cvals), linestyle="--")
        ax.axvline(np.mean(nhvals), linestyle="--")
        ax.axvline(np.mean(hvals), linestyle="--")

        ax.set_title(f"[{bundle.dataset}] Correct vs Hall vs Non-hall | {m}")
        ax.set_xlabel(m)
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)

        save_fig(fig, out_dir / f"dist_correct_vs_hall_vs_nonhall__{m}.png")


def plot_paired_abnormality_scatter(
    *,
    bundle: DatasetBundle,
    vp: VariantPack,
    paired_mask: np.ndarray,
    correct_full_mask: np.ndarray,
    metric: str,
    out_dir: Path,
):
    vr_full = vp.variant_results["full"]
    vr_hall = vp.variant_results["hall"]
    vr_nonhall = vp.variant_results["non_hall"]

    if metric not in vr_full.metric_scores or metric not in vr_hall.metric_scores or metric not in vr_nonhall.metric_scores:
        return

    cvals = vr_full.metric_scores[metric][correct_full_mask]
    cvals = cvals[np.isfinite(cvals)]
    if len(cvals) < 20:
        return

    c_mean = float(np.mean(cvals))
    c_std = float(np.std(cvals, ddof=1)) + EPS

    hall = vr_hall.metric_scores[metric][paired_mask]
    nonhall = vr_nonhall.metric_scores[metric][paired_mask]
    valid = np.isfinite(hall) & np.isfinite(nonhall)

    hall = hall[valid]
    nonhall = nonhall[valid]
    if len(hall) < 20:
        return

    hall_abn = np.abs(hall - c_mean) / c_std
    nonhall_abn = np.abs(nonhall - c_mean) / c_std
    diff = hall_abn - nonhall_abn

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # scatter
    ax = axes[0]
    ax.scatter(nonhall_abn, hall_abn, alpha=0.55, s=18)
    lim = float(max(nonhall_abn.max(), hall_abn.max()))
    ax.plot([0, lim], [0, lim], "k--", alpha=0.6)
    ax.set_xlabel("Non-hall abnormality")
    ax.set_ylabel("Hall abnormality")
    ax.set_title(f"Paired abnormality scatter | {metric}\n%hall>nonhall = {np.mean(diff>0)*100:.1f}%")

    # histogram of diff
    ax = axes[1]
    ax.hist(diff, bins=35, alpha=0.8)
    ax.axvline(np.mean(diff), linestyle="--")
    ax.axvline(0.0, color="k", linewidth=1)
    ax.set_xlabel("Hall_abn - NonHall_abn")
    ax.set_ylabel("Count")
    ax.set_title("Abnormality difference distribution")

    fig.suptitle(f"[{bundle.dataset}] Hall vs Non-hall (paired) abnormality | {metric}", fontsize=12)
    save_fig(fig, out_dir / f"paired_abnormality__{metric}.png")


# %%
for d, b in bundles.items():
    print("=" * 80)
    print(f"[{d}] Hallucination attribution")

    vp = variant_packs[d]
    out_dir = ensure_dir(OUT_ROOT / d / "hall_attribution")

    paired_mask = build_hall_paired_subset(b, vp)
    correct_full_mask = get_correct_full_mask(b, vp)

    print(f"  paired_mask (incorrect & has_hall & hall/non_hall valid): {int(paired_mask.sum())}")
    print(f"  correct_full_mask: {int(correct_full_mask.sum())}")

    if paired_mask.sum() < 20 or correct_full_mask.sum() < 50:
        print("  Too few samples for stable hallucination attribution; skip.")
        continue

    # attribution table
    metrics_avail = [m for m in REQUESTED_METRICS if m in vp.metric_directions]
    df_attr = hallucination_attribution_table(
        bundle=b,
        vp=vp,
        paired_mask=paired_mask,
        correct_full_mask=correct_full_mask,
        metrics=metrics_avail,
    )
    df_attr.to_csv(out_dir / "hall_attribution_table.csv", index=False)
    print(f"  Saved: {out_dir / 'hall_attribution_table.csv'}")
    print(df_attr.head(12).round(4).to_string(index=False))

    # distribution plots: correct vs hall vs nonhall
    # 选 top metrics（按 hall_more_abnormal 排序前几）
    top_metrics = df_attr["metric"].head(9).tolist() if len(df_attr) > 0 else metrics_avail[:9]
    plot_hall_nonhall_vs_correct_distribution(
        bundle=b,
        vp=vp,
        paired_mask=paired_mask,
        correct_full_mask=correct_full_mask,
        metrics=top_metrics,
        out_dir=out_dir,
        max_metrics=9,
    )

    # paired scatter for最强的一个 metric
    if len(df_attr) > 0:
        best_m = df_attr.iloc[0]["metric"]
        plot_paired_abnormality_scatter(
            bundle=b,
            vp=vp,
            paired_mask=paired_mask,
            correct_full_mask=correct_full_mask,
            metric=best_m,
            out_dir=out_dir,
        )
        print(f"  Saved paired scatter for best metric: {best_m}")

# %% [markdown]
# ## 9. 额外：错误但没有 hallucination span 的样本（non-hall errors）是什么样？
#
# 你在统计上关心 “有多少错误的是没有幻觉的”。  
# 这一步（可选）会把错误拆成两类：
# - Incorrect + has_hall
# - Incorrect + no_hall
#
# 然后用 `full span` 的 metrics 看分布（通常会看到：no_hall 的错误可能更接近 correct）。

# %%
def plot_nonhall_error_vs_hall_error_vs_correct_full(
    *,
    bundle: DatasetBundle,
    vp: VariantPack,
    metrics: List[str],
    out_dir: Path,
    max_metrics: int = 9,
):
    y = bundle.labels
    correct = (y == 1)
    incorrect = (y == 0)

    has_hall = bundle.spans.has_hall_mask()
    hall_err = incorrect & has_hall
    nonhall_err = incorrect & (~has_hall)

    vr_full = vp.variant_results.get("full", None)
    if vr_full is None:
        return

    # 需要 full valid
    full_valid = vr_full.valid_mask
    correct = correct & full_valid
    hall_err = hall_err & full_valid
    nonhall_err = nonhall_err & full_valid

    metrics = [m for m in metrics if m in vr_full.metric_scores]
    metrics = metrics[:max_metrics]

    for m in metrics:
        cvals = vr_full.metric_scores[m][correct]
        hvals = vr_full.metric_scores[m][hall_err]
        nhvals = vr_full.metric_scores[m][nonhall_err]

        cvals = cvals[np.isfinite(cvals)]
        hvals = hvals[np.isfinite(hvals)]
        nhvals = nhvals[np.isfinite(nhvals)]

        if len(cvals) < 50 or len(hvals) < 20 or len(nhvals) < 20:
            continue

        fig, ax = plt.subplots(1, 1, figsize=(9, 4))
        ax.hist(cvals, bins=35, density=True, alpha=0.45, label=f"Correct(full) n={len(cvals)}")
        ax.hist(nhvals, bins=35, density=True, alpha=0.45, label=f"Incorrect(no-hall, full) n={len(nhvals)}")
        ax.hist(hvals, bins=35, density=True, alpha=0.45, label=f"Incorrect(has-hall, full) n={len(hvals)}")

        ax.axvline(np.mean(cvals), linestyle="--")
        ax.axvline(np.mean(nhvals), linestyle="--")
        ax.axvline(np.mean(hvals), linestyle="--")

        ax.set_title(f"[{bundle.dataset}] Full-span: Correct vs NonHallError vs HallError | {m}")
        ax.set_xlabel(m)
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)

        save_fig(fig, out_dir / f"dist_full_correct_vs_nonhallerr_vs_hallerr__{m}.png")


# %%
for d, b in bundles.items():
    print("=" * 80)
    print(f"[{d}] Optional: non-hall errors vs hall errors (full span)")

    vp = variant_packs[d]
    out_dir = ensure_dir(OUT_ROOT / d / "error_types_fullspan")

    plot_nonhall_error_vs_hall_error_vs_correct_full(
        bundle=b,
        vp=vp,
        metrics=REQUESTED_METRICS,
        out_dir=out_dir,
        max_metrics=9,
    )
    print(f"  Saved plots under: {out_dir}")

# %% [markdown]
# ## 10. 自动总结（把“故事”写出来的关键句）
#
# 你要的结论是：
# - **hallucination span / 错误 span 提供了大部分 signal**
# - non-hall（同一 response 的剩余部分）更接近 correct 的分布
# - answer span 通常很短而且噪声大；reasoning span（特别是含 hallucination 的部分）才是主要来源
#
# 这一节把关键统计打印出来，方便你直接拿去写 paper/slide。

# %%
def summarize_story(bundle: DatasetBundle, vp: VariantPack) -> None:
    d = bundle.dataset
    y = bundle.labels
    correct = (y == 1)
    incorrect = (y == 0)

    has_hall = bundle.spans.has_hall_mask()
    n_all = len(y)

    n_hall = int(has_hall.sum())
    n_hall_incorrect = int((has_hall & incorrect).sum())
    n_hall_correct = int((has_hall & correct).sum())
    n_incorrect = int(incorrect.sum())
    n_incorrect_nohall = int((incorrect & (~has_hall)).sum())

    print("=" * 80)
    print(f"[{d}] STORY SUMMARY")
    print("-" * 80)
    print(f"Total samples: {n_all}")
    print(f"Incorrect: {n_incorrect}")
    print(f"Has hallucination spans: {n_hall}")
    print(f"  HasHall & Incorrect: {n_hall_incorrect} ({(n_hall_incorrect/max(n_hall,1))*100:.1f}% of HasHall)")
    print(f"  HasHall & Correct:   {n_hall_correct} ({(n_hall_correct/max(n_hall,1))*100:.1f}% of HasHall)")
    print(f"Non-hall errors (Incorrect & NoHall): {n_incorrect_nohall} ({(n_incorrect_nohall/max(n_incorrect,1))*100:.1f}% of Incorrect)")

    # answer vs reasoning AUROC（在共同 subset 上）
    subset_ar = build_answer_reasoning_subset(bundle, vp)
    if subset_ar.sum() >= 20:
        metrics = [m for m in REQUESTED_METRICS if m in vp.metric_directions]
        au_df = auroc_table_for_variants(
            bundle=bundle,
            vp=vp,
            subset_mask=subset_ar,
            variants=["answer", "before_answer"],
            requested_metrics=metrics,
        )
        # 统计 reasoning 是否整体更强
        if len(au_df) > 0:
            au_df["delta_reasoning_minus_answer"] = au_df["auroc_before_answer"] - au_df["auroc_answer"]
            mean_delta = float(np.nanmean(au_df["delta_reasoning_minus_answer"]))
            frac_pos = float(np.mean(au_df["delta_reasoning_minus_answer"] > 0) * 100.0)
            print("\n[Answer vs Reasoning] (same subset)")
            print(f"  mean(AUROC_reasoning - AUROC_answer) = {mean_delta:+.3f}")
            print(f"  %metrics where reasoning > answer = {frac_pos:.1f}%")
            top = au_df.sort_values("delta_reasoning_minus_answer", ascending=False).head(5)
            print("  Top metrics where reasoning >> answer:")
            print(top[["metric", "auroc_answer", "auroc_before_answer", "delta_reasoning_minus_answer"]].round(3).to_string(index=False))
    else:
        print("\n[Answer vs Reasoning] subset too small, skip AUROC summary.")

    # hallucination attribution（paired）
    paired_mask = build_hall_paired_subset(bundle, vp)
    correct_full_mask = get_correct_full_mask(bundle, vp)
    if paired_mask.sum() >= 20 and correct_full_mask.sum() >= 50:
        metrics = [m for m in REQUESTED_METRICS if m in vp.metric_directions]
        df_attr = hallucination_attribution_table(
            bundle=bundle,
            vp=vp,
            paired_mask=paired_mask,
            correct_full_mask=correct_full_mask,
            metrics=metrics,
        )
        if len(df_attr) > 0:
            mean_pct = float(np.mean(df_attr["pct_hall_more_abnormal"]))
            mean_diff = float(np.mean(df_attr["abn_diff_mean"]))
            print("\n[Hallucination Attribution] (paired, same incorrect samples)")
            print(f"  avg % hall more abnormal than non-hall = {mean_pct:.1f}%")
            print(f"  avg abnormality diff mean (hall - nonhall) = {mean_diff:+.3f}")
            top = df_attr.head(5)
            print("  Strongest evidence metrics (by % hall more abnormal):")
            print(top[["metric", "pct_hall_more_abnormal", "abn_diff_mean", "wilcoxon_p_hall_vs_nonhall_abn"]].round(4).to_string(index=False))

            # 一句结论
            if mean_pct > 60:
                print("\n=> 结论：多数指标显示 **hall span 更异常**，signal 主要集中在 hallucination tokens。")
            elif mean_pct < 40:
                print("\n=> 结论：多数指标显示 non-hall 更异常，signal 可能更多来自非 hallucination 区域（需要复核 span 标注/定义）。")
            else:
                print("\n=> 结论：signal 更分散（metric-dependent），可能存在多种错误类型。")
    else:
        print("\n[Hallucination Attribution] subset too small or no hall spans; skip.")

    print("-" * 80)
    print("建议写作句式：")
    print("1) 我们先统计错误类型：hallucinated errors vs non-hall errors（数量级/占比）。")
    print("2) 在含 hallucination 的错误样本中，同一 response 内 hall span 的 metric 分布显著偏离 correct，而 non-hall 部分与 correct 重叠更多。")
    print("3) Answer span 通常短且噪声大，Reasoning span（尤其是 hallucination tokens）承载主要可分信号。")
    print("=" * 80)


# %%
for d, b in bundles.items():
    summarize_story(b, variant_packs[d])

# %% [markdown]
# # DONE
#
# 输出文件都在 `OUT_ROOT/<dataset>/...` 下面：
# - counts_hall_correctness.csv
# - metric_directions.csv
# - answer_reasoning/ 下的 AUROC 表 + 分布图
# - hall_attribution/ 下的 attribution 表 + 分布图 + paired scatter
# - error_types_fullspan/ 下的 error 类型分布图（可选）


# %%
# %% [markdown]
# ### Top-tier Distribution Collage for Hallucination Attribution (Figure-ready)
# 
# This cell generates a 2x4 collage of density distributions for 8 strongest metrics.
# - Green: Correct (full span)
# - Purple: Hall span (same incorrect samples)
# - Blue: Non-hall span (same incorrect samples)
# Saves high-quality PNG for paper.

# %%
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# 配置（改这里选 metrics）
TOP_METRICS = [
    "state_angle_pi_mean",   # 98.5%
    "coe_c",                 # 98.5%
    "orth_ratio",            # 97.8% (新加的强指标)
    "efficiency",            # 97.8%
    "radial_signed_ratio",   # 97.8%
    "curvature_mean", # 你关心的 curvature
    "norm_drift_signed",     # NDR-like (norm drift)
    "ndr",         # 98.5%
]

# 数据 mask（直接用你 notebook 的）
correct_full_mask = get_correct_full_mask(bundle, vp)  # 从之前
paired_mask = build_hall_paired_subset(bundle, vp)     # 从之前

vr_full = vp.variant_results["full"]
vr_hall = vp.variant_results["hall"]
vr_nonhall = vp.variant_results["non_hall"]

# 输出目录
out_dir = ensure_dir(OUT_ROOT / bundle.dataset / "hall_attribution")
fig_path = out_dir / "distribution_collage_top8.png"

# 绘图
sns.set_style("white")
sns.set_palette("husl")
fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=False, constrained_layout=True)
axes = axes.flatten()

for idx, m in enumerate(TOP_METRICS):
    ax = axes[idx]
    
    # 数据
    cvals = vr_full.metric_scores[m][correct_full_mask]
    hvals = vr_hall.metric_scores[m][paired_mask]
    nhvals = vr_nonhall.metric_scores[m][paired_mask]
    
    cvals = cvals[np.isfinite(cvals)]
    hvals = hvals[np.isfinite(hvals)]
    nhvals = nhvals[np.isfinite(nhvals)]
    
    # Density hist
    sns.histplot(cvals, kde=True, stat="density", alpha=0.5, label="Correct (full)", color="#2ecc71", ax=ax, bins=40)
    sns.histplot(nhvals, kde=True, stat="density", alpha=0.5, label="Non-hall (same resp.)", color="#3498db", ax=ax, bins=40)
    sns.histplot(hvals, kde=True, stat="density", alpha=0.6, label="Hallucinated", color="#9b59b6", ax=ax, bins=40)
    
    # Mean lines
    ax.axvline(np.mean(cvals), color="#2ecc71", linestyle="--", linewidth=1.5)
    ax.axvline(np.mean(nhvals), color="#3498db", linestyle="--", linewidth=1.5)
    ax.axvline(np.mean(hvals), color="#9b59b6", linestyle="--", linewidth=1.5)
    
    ax.set_title(f"{m.replace('_', ' ').title()}", fontsize=12, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Density" if idx % 4 == 0 else "")
    ax.legend(fontsize=9, framealpha=0.9)

# 隐藏空子图（如不到8个）
for idx in range(len(TOP_METRICS), len(axes)):
    axes[idx].axis("off")

fig.suptitle("Geometric Signal Localization to Hallucinated Spans (GSM8K)\n"
             "Distributions on the same 137 incorrect responses (hall vs non-hall) vs correct (n=1128)",
             fontsize=14, fontweight="bold", y=1.02)

save_fig(fig, fig_path, dpi=300)
print(f"Saved top-tier collage: {fig_path.resolve()}")

# %% [markdown]
#

# %%
# %% [markdown]
# ### Check Span Length Confound in Hall Attribution

# %%
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

# 数据
paired_mask = build_hall_paired_subset(bundle, vp)
vr_hall = vp.variant_results["hall"]
vr_nonhall = vp.variant_results["non_hall"]

hall_len = vr_hall.token_counts[paired_mask]
nonhall_len = vr_nonhall.token_counts[paired_mask]

print(f"Hall span mean/median length: {hall_len.mean():.1f} / {np.median(hall_len):.1f}")
print(f"Non-hall span mean/median length: {nonhall_len.mean():.1f} / {np.median(nonhall_len):.1f}")
print(f"Ratio (hall/non-hall mean): {hall_len.mean() / nonhall_len.mean():.2f}")

# 分布图
fig, ax = plt.subplots(1, 1, figsize=(8, 4))
sns.histplot(hall_len, label=f"Hall (n={len(hall_len)})", alpha=0.6, bins=30, color="#9b59b6")
sns.histplot(nonhall_len, label=f"Non-hall (n={len(nonhall_len)})", alpha=0.6, bins=30, color="#3498db")
ax.set_xlabel("Span Token Length")
ax.set_ylabel("Count")
ax.set_title("Hall vs Non-hall Span Length Distribution (paired samples)")
ax.legend()
plt.show()

# 示例：与 strong metric abnormality 相关性 (用 coe_c 或 state_angle_pi_mean)
m = "coe_c"  # 或 "state_angle_pi_mean"
scores_hall = vr_hall.metric_scores[m][paired_mask]
scores_nonhall = vr_nonhall.metric_scores[m][paired_mask]

# abnormality (用 correct mean/std)
correct_vals = vr_full.metric_scores[m][correct_full_mask]
c_mean = np.mean(correct_vals)
c_std = np.std(correct_vals)

abn_hall = np.abs(scores_hall - c_mean) / c_std
abn_nonhall = np.abs(scores_nonhall - c_mean) / c_std

# 相关性
corr_hall, p_hall = pearsonr(hall_len, abn_hall)
corr_nonhall, p_nonhall = pearsonr(nonhall_len, abn_nonhall)

print(f"\nCorrelation (length vs abnormality) for {m}:")
print(f"  Hall: r={corr_hall:.3f}, p={p_hall:.3f}")
print(f"  Non-hall: r={corr_nonhall:.3f}, p={p_nonhall:.3f}")

# %% [markdown]
#
