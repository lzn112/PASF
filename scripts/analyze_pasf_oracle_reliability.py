from __future__ import annotations

"""Recording-paired oracle comparison and gamma-stratified downstream outcomes."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pasf_archive_common import ROOTS, TARGETS, digest

SEEDS = (7, 17, 23, 42, 1337)
KEYS = ["backbone", "target", "subject_id", "recording_id"]
EDGES = np.array([0., .2, .4, .6, .8, 1.])
BIN_LABELS = ("[0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1]")
TOL = 1e-12


def rng_for(*parts):
    seed = int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")
    return np.random.default_rng(seed)


def gamma_bin(values):
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("Gamma must be finite and in [0,1]")
    # Interior boundaries belong to the bin on the right. No overlapping bins.
    return np.minimum(np.searchsorted(EDGES, values, side="right") - 1, 4)


def interval(frame, columns, *, samples, label, macro=False):
    """Paired recording bootstrap, stratified by domain; fixed domain composition."""
    if len(frame) == 0:
        return {f"{c}_{s}": np.nan for c in columns for s in ("mean", "low", "high")}
    groups = [g[columns].to_numpy(float) for _, g in frame.groupby("target", sort=True)]
    weights = np.ones(len(groups)) if macro else np.array([len(g) for g in groups], float)
    weights /= weights.sum()
    rng = rng_for(label, "bootstrap")
    draws = np.zeros((samples, len(columns)))
    point = np.zeros(len(columns))
    for w, group in zip(weights, groups):
        point += w * group.mean(0)
        for start in range(0, samples, 250):
            n = min(250, samples - start)
            indices = rng.integers(0, len(group), size=(n, len(group)))
            draws[start:start+n] += w * group[indices].mean(1)
    limits = np.quantile(draws, [.025, .975], axis=0)
    return {f"{col}_{suffix}": float(values[j]) for j, col in enumerate(columns)
            for suffix, values in (("mean", point), ("low", limits[0]), ("high", limits[1]))}


def collapse_seeds(frame):
    if frame.duplicated([*KEYS, "seed"]).any():
        raise ValueError("Duplicate seed-recording observations")
    counts = frame.groupby(KEYS).seed.nunique()
    if not (counts == len(SEEDS)).all() or set(frame.seed.unique()) != set(SEEDS):
        raise ValueError("Five complete seeds are required; no seed is an independent recording")
    values = ["gamma", "delta_f1", "f1_source", "f1_predicted", "seed_negative"]
    out = frame.groupby(KEYS, as_index=False)[values].mean()
    out["negative"] = (out.delta_f1 < -TOL).astype(float)
    out["bin"] = gamma_bin(out.gamma)
    out["n_seeds"] = len(SEEDS)
    # These datasets have one recording per subject. Reject pseudoreplication if that changes.
    if out.duplicated(["backbone", "target", "subject_id"]).any():
        raise ValueError("Repeated subjects require a subject-cluster bootstrap")
    return out


def load_reliability():
    parts, provenance = [], []
    for backbone, pasf_root in ROOTS.items():
        metrics_path = ROOT / f"runs/{backbone}_pasf_paired_recording_stats/paired_metrics_by_seed_recording.csv"
        frame = pd.read_csv(metrics_path, dtype={"subject_id": str, "recording_id": str})
        frame = frame.loc[frame.baseline.eq("source_only")].copy()
        expected_keys = frame[["seed", "target", "subject_id", "recording_id"]]
        if expected_keys.duplicated().any():
            raise ValueError("Duplicate paired baseline rows")
        diagnostics = []
        provenance.append({"path": str(metrics_path), "sha256": digest(metrics_path)})
        for seed in SEEDS:
            for target in TARGETS:
                path = pasf_root / f"seed{seed}" / target / "recording_diagnostics.csv"
                d = pd.read_csv(path, dtype={"subject_id": str, "recording_id": str})
                d["seed"], d["target"] = seed, target
                diagnostics.append(d[["seed", "target", "subject_id", "recording_id", "selected_strength"]])
                provenance.append({"path": str(path), "sha256": digest(path)})
        diagnostic = pd.concat(diagnostics, ignore_index=True)
        join_keys = ["seed", "target", "subject_id", "recording_id"]
        merged = frame.merge(diagnostic, on=join_keys, validate="one_to_one", how="outer", indicator=True)
        if not merged._merge.eq("both").all():
            raise ValueError("Gamma / metric recording mismatch")
        merged["backbone"] = backbone
        merged = merged.rename(columns={"selected_strength": "gamma", "delta_macro_f1": "delta_f1",
            "macro_f1_baseline": "f1_source", "macro_f1_pasf": "f1_predicted"})
        np.testing.assert_allclose(merged.delta_f1, merged.f1_predicted - merged.f1_source, atol=1e-12)
        merged["seed_negative"] = (merged.delta_f1 < -TOL).astype(float)
        merged["bin"] = gamma_bin(merged.gamma)
        parts.append(merged[[*KEYS, "seed", "n_epochs", "gamma", "delta_f1", "f1_source", "f1_predicted", "seed_negative", "bin"]])
    return pd.concat(parts, ignore_index=True), provenance


def bin_summary(frame, *, samples, by_seed=False):
    rows = []
    grouping = ["backbone", "seed"] if by_seed else ["backbone"]
    for key, part in frame.groupby(grouping, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        identity = dict(zip(grouping, key))
        for scope in ("pooled_recordings", *TARGETS):
            subset = part if scope == "pooled_recordings" else part.loc[part.target.eq(scope)]
            for bin_id, label in enumerate(BIN_LABELS):
                group = subset.loc[subset.bin.eq(bin_id)].copy()
                if by_seed:
                    group["negative"] = group.seed_negative
                row = dict(**identity, scope=scope, bin=bin_id, gamma_bin=label,
                    n_recordings=len(group), gamma_mean=group.gamma.mean())
                row.update({f"n_{target}": int(group.target.eq(target).sum()) for target in TARGETS})
                row.update(interval(group, ["delta_f1", "negative", "seed_negative"], samples=samples,
                                    label=(key, scope, bin_id)))
                rows.append(row)
    return pd.DataFrame(rows)


def adjusted_correlation(frame, outcome, *, permutations, label):
    """Partial Spearman: residualize global ranks on domain fixed effects.

    Permute outcome ranks within domain. This preserves domain composition and
    tests within-domain association, rather than attributing domain differences
    to gamma. No regression is fit to the five binned means.
    """
    x, y = rankdata(frame.gamma), rankdata(frame[outcome])
    groups = [np.flatnonzero(frame.target.to_numpy() == target) for target in sorted(frame.target.unique())]
    for idx in groups:
        x[idx] -= x[idx].mean()
        y[idx] -= y[idx].mean()
    norm = np.sqrt(x @ x * (y @ y))
    if norm == 0:
        return np.nan, np.nan
    observed = float(x @ y / norm)
    rng = rng_for(label, "permutation")
    exceed = 0
    for start in range(0, permutations, 250):
        count = min(250, permutations-start)
        products = np.zeros(count)
        for idx in groups:
            orders = np.argsort(rng.random((count, len(idx))), axis=1)
            products += np.sum(y[idx][orders] * x[idx], axis=1)
        exceed += int(np.sum(np.abs(products / norm) >= abs(observed)-1e-15))
    return observed, (exceed+1)/(permutations+1)


def correlations(frame, *, permutations):
    rows = []
    for backbone, part in frame.groupby("backbone"):
        for scope in ("pooled_recordings", "domain_adjusted", *TARGETS):
            group = part if scope in ("pooled_recordings", "domain_adjusted") else part.loc[part.target.eq(scope)]
            for outcome in ("delta_f1", "negative"):
                if scope == "domain_adjusted":
                    rho, p = adjusted_correlation(group, outcome, permutations=permutations,
                                                  label=(backbone, scope, outcome))
                elif group[outcome].nunique() < 2 or group.gamma.nunique() < 2:
                    rho, p = np.nan, np.nan
                else:
                    rho, p = spearmanr(group.gamma, group[outcome])
                rows.append(dict(backbone=backbone, scope=scope, outcome=outcome,
                    n_recordings=len(group), rho=rho, p_two_sided=p,
                    test="within-domain permutation" if scope == "domain_adjusted" else "Spearman asymptotic"))
    result = pd.DataFrame(rows)
    # One exploratory family includes both outcomes, all scopes, and both backbones.
    finite = result.index[result.p_two_sided.notna()]
    order = result.loc[finite].sort_values("p_two_sided").index
    corrected = np.maximum.accumulate(result.loc[order, "p_two_sided"].to_numpy() * np.arange(len(order), 0, -1))
    result.loc[order, "p_holm_all_tests"] = np.minimum(corrected, 1)
    return result


def oracle_summary(root, output, per_seed, *, samples):
    files = sorted(root.glob("*/seed*/*/recording_metrics.csv"))
    if not files:
        return None
    frames = [pd.read_csv(path, dtype={"subject_id": str, "recording_id": str}) for path in files]
    frame = pd.concat(frames, ignore_index=True)
    validate_oracle_matrix(frame, files)
    return oracle_summary_from_frame(frame, output, per_seed, samples=samples)


def oracle_summary_from_frame(frame, output, per_seed, *, samples):
    """Same statistical computation for archived measurements and fresh inference."""
    validate_oracle_matrix(frame, [])
    if frame.duplicated([*KEYS, "seed"]).any():
        raise ValueError("Duplicate oracle recording rows")
    audit = frame.merge(per_seed, on=[*KEYS, "seed"], suffixes=("", "_archived"), validate="one_to_one")
    if len(audit) != len(frame):
        raise ValueError("Oracle/reliability keys disagree")
    for field in ("f1_source", "f1_predicted"):
        np.testing.assert_allclose(audit[field], audit[field+"_archived"], atol=1e-12)
    np.testing.assert_allclose(audit.gamma_predicted, audit.gamma, atol=1e-12)
    frame.to_csv(output / "oracle_by_seed_recording.csv", index=False)
    rows, support = [], []
    for backbone, part in frame.groupby("backbone"):
        seed_set = sorted(part.seed.unique().tolist())
        for target in TARGETS:
            counts = part.loc[part.target.eq(target)].groupby(["subject_id", "recording_id"]).first()
            support.append(dict(backbone=backbone, target=target, n_total=len(counts),
                n_eligible=int(counts.oracle_eligible.sum()),
                n_min10=int((counts.min_true_state_epochs >= 10).sum())))
        for minimum in (1, 10):
            eligible = part.loc[part.min_true_state_epochs >= minimum].copy()
            for col in ("f1_source", "f1_predicted", "f1_oracle", "f1_oracle_fixed_gamma"):
                eligible[f"negative_{col}"] = (eligible[col] - eligible.f1_source < -TOL).astype(float)
            # Average model-seed metrics before defining recording NTR.
            numeric = ["f1_source", "f1_predicted", "f1_oracle", "f1_oracle_fixed_gamma"]
            group = eligible.groupby(KEYS, as_index=False)[numeric].mean()
            if not (eligible.groupby(KEYS).seed.nunique() == len(seed_set)).all():
                raise ValueError("Incomplete oracle seed matrix")
            group["gap"] = group.f1_oracle - group.f1_predicted
            group["gap_fixed_gamma"] = group.f1_oracle_fixed_gamma - group.f1_predicted
            for method in ("predicted", "oracle", "oracle_fixed_gamma"):
                group[f"negative_{method}"] = (group[f"f1_{method}"] - group.f1_source < -TOL).astype(float)
            group["ntr_gap"] = group.negative_oracle - group.negative_predicted
            for scope in ("macro_domains", "pooled_recordings", *TARGETS):
                selected = group if scope in ("macro_domains", "pooled_recordings") else group.loc[group.target.eq(scope)]
                columns = [*numeric, "gap", "gap_fixed_gamma", "negative_predicted", "negative_oracle",
                           "negative_oracle_fixed_gamma", "ntr_gap"]
                row = dict(backbone=backbone, seeds=",".join(map(str, seed_set)), scope=scope,
                           min_state_epochs=minimum, n_recordings=len(selected))
                row.update(interval(selected, columns, samples=samples,
                                    label=(backbone, scope, minimum), macro=scope == "macro_domains"))
                rows.append(row)
    pd.DataFrame(support).to_csv(output / "oracle_support.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(output / "oracle_summary.csv", index=False)
    return result


def validate_oracle_matrix(frame, files):
    """Never report a partial run as a four-domain, two-backbone result."""
    seeds = sorted(frame.seed.unique())
    expected = {(b, s, t) for b in ROOTS for s in seeds for t in TARGETS}
    actual = set(frame[["backbone", "seed", "target"]].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(f"Oracle matrix incomplete; missing {sorted(expected-actual)}")
    for path in files:
        marker = path.parent / "complete.json"
        if not marker.is_file():
            raise ValueError(f"Oracle completion marker missing: {marker}")
        completion = json.loads(marker.read_text())
        protocol = json.loads((path.parent / "protocol.json").read_text())
        if protocol.get("max_records", 0) != 0:
            raise ValueError("Smoke-run subset cannot enter the final oracle analysis")
        if completion["fingerprint"] != protocol["fingerprint"]:
            raise ValueError("Oracle completion/protocol fingerprint mismatch")


def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |",
                       *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def write_report(output, bins, corr, oracle):
    names = {"usleep": "U-Sleep", "cnn_transformer": "CNN-Transformer"}
    lines = ["# PASF Oracle-state 与 γ 分层下游表现分析", "", "实验日期：2026-08-30；解释修订：2026-08-31。所有数值均来自本地真实实验，未使用模拟数据。数值未因解释修订而改变。", "",
        "## 1. Oracle-state：严格配对的状态替换", "",
        "使用正式的无 source prior shared-energy PASF。固定 checkpoint、源域阶段模板、目标 recording、Welch PSD、"
        "平滑（ridge=0.001, smoothness=1）、12 dB 限幅、输入预处理和冻结分类器。仅将状态权重从源模型 soft probability "
        "替换为真实阶段 one-hot；oracle 的曲线与 γ 均由同一个 estimator 重新计算。另加 oracle 曲线 + predicted γ 对照，"
        "区分曲线变化与强度变化。", "",
        "Oracle 使用目标标签，仅用于 estimator 诊断，不是可部署算法，也不是经过优化的性能上界。"
        "本次 oracle 为 seed 42，两个骨干、四个完整目标域；下列区间反映 recording 抽样不确定性，不能代表训练 seed 不确定性。", ""]
    support = pd.read_csv(output / "oracle_support.csv")
    lines += [markdown_table(["数据集", "全部 recording", "五阶段齐全", "每阶段至少10 epochs"],
        [[row.target, row.n_total, row.n_eligible, row.n_min10]
         for row in support.loc[support.backbone.eq("usleep")].itertuples()]), "",
        "主比较仅包含每个骨干同一批 716/740 条五阶段齐全的 recording。缺少阶段的 24 条不做伪标签填补，"
        "同时从 predicted 和 oracle 对照中排除，但仍进入 γ 分析。", ""]
    main = oracle.loc[oracle.scope.eq("macro_domains") & oracle.min_state_epochs.eq(1)].set_index("backbone")
    lines += [markdown_table(["骨干", "Source F1", "Predicted-state F1", "Oracle-state F1", "Oracle−predicted (pp), 95% CI", "固定 predicted γ 的 gap (pp)"],
        [[names[b], f"{r.f1_source_mean:.4f}", f"{r.f1_predicted_mean:.4f}", f"{r.f1_oracle_mean:.4f}",
          f"{100*r.gap_mean:+.3f} [{100*r.gap_low:+.3f}, {100*r.gap_high:+.3f}]", f"{100*r.gap_fixed_gamma_mean:+.3f}"]
         for b, r in main.iterrows()]), "",
        "上表先在每个目标域内平均 recording F1，再对四域等权平均。pp 表示 F1 百分点；"
        "使用 10,000 次按目标域分层、paired recording bootstrap。各域详情与更严格的每阶段至少10 epochs敏感性分析见 oracle_summary.csv。", ""]
    domain = oracle.loc[oracle.scope.isin(TARGETS) & oracle.min_state_epochs.eq(1)]
    lines += [markdown_table(["骨干", "数据集", "Oracle−predicted (pp)", "95% CI (pp)", "Predicted NTR", "Oracle NTR"],
        [[names[r.backbone], r.scope, f"{100*r.gap_mean:+.3f}", f"[{100*r.gap_low:+.3f}, {100*r.gap_high:+.3f}]",
          f"{100*r.negative_predicted_mean:.1f}%", f"{100*r.negative_oracle_mean:.1f}%"] for r in domain.itertuples()]), "",
        "该结果量化真实状态可带来的性能变化；即使 gap 很小，也不能证明状态估计完全正确，"
        "更不能排除源模板偏差或 estimator 结构限制。固定 γ 对照用于检查改变 γ 是否解释主要差异。", "",
        "## 2. γ：可校正共享偏移的能量占比", "",
        "γ 从定义上就是偏移成分的比例，不是 estimator 置信度、预测可靠性或校正成功概率。"
        "在 PASF 的分解假设下，跨状态共享偏移是拟校正的成分，状态特异偏移不作为该共享校正的目标。"
        "严格地说，γ 衡量的是估计的共享偏移能量占总估计偏移能量的比例；共享成分是否确实对应应去除的偏移，是另一个需要机制实验支持的问题。", "",
        r"\[\gamma_r=\frac{E_{\mathrm{shared},r}}{E_{\mathrm{shared},r}+E_{\mathrm{state},r}+\epsilon}\]", "",
        "其中 shared 是五条平滑后状态残差曲线的等权均值，state 是各状态曲线相对该均值的偏离。"
        "两项能量之和等于各状态残差曲线均方能量的平均，因此这里的比重具体是能量比重。"
        "除数值稳定项外，将所有残差曲线同时乘以同一个系数不会改变 γ，却会改变绝对校正量；"
        "所以 γ 的定义本身不要求 ΔF1 随其单调增加，也不要求 NTR 随其单调下降。", "",
        "### 按 γ 分桶观察下游表现", "",
        "两个骨干各 740 条 recording，每条使用 seed 7、17、23、42、1337。先在每条 recording 内跨 seed 平均 γ 和配对 ΔF1，"
        "再分桶；训练 seed 不是独立 recording。ΔF1 = PASF F1 − 同 seed source-only F1。"
        "NTR = 桶内 seed-mean ΔF1 < −1e−12 的 recording 比例；零差异不计负迁移。", "",
        "区间为 [0,.2)、[.2,.4)、[.4,.6)、[.6,.8)、[.8,1]：内边界归右桶，1 包含在末桶。"
        "误差条来自按目标域分层的 recording bootstrap，保持各桶观察到的域组成；空桶为缺失而非零。", ""]
    for backbone in names:
        selected = bins.loc[bins.backbone.eq(backbone) & bins.scope.eq("pooled_recordings")]
        lines += [f"### {names[backbone]}", "", markdown_table(["γ 桶", "n", "平均 ΔF1 (pp)", "95% CI (pp)", "NTR", "NTR 95% CI"],
            [[r.gamma_bin, r.n_recordings, f"{100*r.delta_f1_mean:+.3f}",
              f"[{100*r.delta_f1_low:+.3f}, {100*r.delta_f1_high:+.3f}]", f"{100*r.negative_mean:.1f}%",
              f"[{100*r.negative_low:.1f}%, {100*r.negative_high:.1f}%]"] for r in selected.itertuples()]), ""]
    lines += ["### 不只看 pooled 曲线", "",
        "相关性在未分桶的 740 条 recording 上计算，不对五个桶均值做相关。控制数据集后的 partial Spearman "
        "先对全局秩去除数据集固定效应，再用 20,000 次域内置换计算双侧 p；同时报告覆盖两个骨干、六个 scope、"
        "两个 outcome 共24项检验的 Holm 校正。", "",
        markdown_table(["骨干", "scope", "outcome", "ρ", "双侧 p", "Holm p"],
            [[names[r.backbone], r.scope, "ΔF1" if r.outcome == "delta_f1" else "负迁移指示变量",
              f"{r.rho:+.3f}", f"{r.p_two_sided:.4g}", f"{r.p_holm_all_tests:.4g}"]
             for r in corr.loc[corr.scope.isin(["pooled_recordings", "domain_adjusted"])].itertuples()]), "",
        markdown_table(["骨干", "HMC ρ(γ,ΔF1)", "ISRUC", "SHHS", "Sleep-EDF"],
            [[names[b], *(f"{corr.loc[corr.backbone.eq(b)&corr.scope.eq(t)&corr.outcome.eq('delta_f1'), 'rho'].iloc[0]:+.3f}" for t in TARGETS)] for b in names]), "",
        "总体上观察到高 γ 往往伴随更大收益，但这是下游关联，不是对 γ 能量占比定义的验证：ISRUC 与 Sleep-EDF 为正向关联，"
        "HMC 和 SHHS 为负向关联；去除数据集效应后相关性明显减弱。域调整后的 ΔF1 检验虽有未校正信号，"
        "在24项 Holm 校正后均未达到0.05；域调整后的 NTR 关联也不显著。这不等于证明不存在关联，"
        "更不能据此判定 γ 的结构性含义失效。", "",
        "高 γ 桶仍约有37%–39%的 recording 负迁移，U-Sleep 的 NTR 也并非随五个桶单调下降。"
        "最低 γ 桶只有11–12条 recording，不宜据此强调局部趋势。这些现象描述不同共享偏移占比下的分类表现，"
        "并非‘可靠性系数不可靠’的证据。下游收益还取决于总偏移的绝对大小、频谱位置、估计误差以及分类器对相应偏移的敏感性。", "",
        "## 3. 对论文表述的影响", "",
        "γ 的含义始终是 estimated shared-shift energy fraction，即模型假设下拟校正共享成分占总偏移能量的比重。"
        "本次实验不支持把它额外解释为普适的收益排序指标，但这不改变其原始定义，也不构成对该定义的否定。"
        "应将本节定位为‘按共享偏移占比分层的下游表现’，而不是‘可靠性校准实验’。"
        "Oracle-state gap 仍然用于诊断替换状态信息带来的下游性能变化，且明确这是单 seed oracle 实验。", "",
        "更直接的 γ 机制检验应在受控条件下独立改变共享偏移与状态特异偏移的能量，"
        "比较估计 γ 与已知共享能量占比，并同时检查偏移恢复误差。区分固定总能量改变占比、"
        "固定占比改变总能量两个因素，才能避免把占比、绝对校正量与分类收益混为一谈。此处只是实验解释与后续设计建议，未新增或重跑受控实验。", "",
        "可用的英文结果表述：", "",
        "> The coefficient gamma quantifies the estimated fraction of residual-shift energy attributable to the state-shared "
        "component, which PASF targets for correction. It is not defined as estimator confidence or the probability of downstream "
        "improvement. Stratification by gamma characterizes downstream outcomes across different shift compositions; "
        "the observed domain-dependent associations do not directly validate or invalidate this energy-fraction interpretation.", "",
        "## 4. 可复现性与文件", "",
        "- oracle_by_seed_recording.csv / oracle_summary.csv / oracle_support.csv：oracle 配对原始统计、汇总和纳入样本。",
        "- reliability_by_seed_recording.csv / reliability_by_recording.csv：五 seed 的配对记录及 recording 均值。",
        "- gamma_bins.csv / gamma_bins_by_seed.csv：主分桶及逐 seed 敏感性分析；seed_negative_mean 另给出先按 seed 判负再取平均的 NTR 口径。",
        "- gamma_correlations.csv / gamma_correlations_by_seed.csv：相关性及逐 seed 描述性分析。",
        "- protocol.json：定义、输入 SHA256 和统计协议；oracle 每个 job 的 protocol.json 还锁定 checkpoint、源模板和输入。",
        "- 图：oracle_state_comparison、gamma_reliability、gamma_by_domain_delta_f1、gamma_by_domain_negative，均导出 PNG/PDF/SVG。", "",
        "复现命令（项目根目录，使用已配置的 Python 环境）：", "", "```powershell",
        "& python scripts/run_pasf_oracle_state.py",
        "& python scripts/analyze_pasf_oracle_reliability.py",
        "& python scripts/plot_pasf_oracle_reliability.py",
        "& python -m pytest tests/test_pasf_oracle_reliability.py tests/test_pasf_shared_energy_strength.py -q",
        "```", "",
        "原始训练、预测及既有结果未覆盖。Oracle runner 可按 recording 恢复，并拒绝复用输入 fingerprint 不一致的输出。"
        "推理保存逐 recording 的 oracle probabilities 与曲线，缺少真实阶段时不伪造结果。", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/pasf_oracle_reliability_20260830")
    parser.add_argument("--oracle-root", type=Path, default=ROOT / "runs/pasf_oracle_state_20260830")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--skip-oracle", action="store_true", help="Analyze reliability while inference is still running")
    parser.add_argument("--archive-input", type=Path,
                        help="Recompute from bundled recording-level CSVs, without EEG or model inference")
    args = parser.parse_args()
    if args.bootstrap < 1 or args.permutations < 1:
        parser.error("bootstrap and permutations must be positive")
    if args.archive_input and (args.output.resolve() == args.archive_input.resolve()
                              or args.archive_input.resolve() in args.output.resolve().parents):
        parser.error("Archive replay output must be separate from the input archive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.archive_input:
        per_seed, oracle_frame, provenance = load_archive(args.archive_input)
    else:
        per_seed, provenance = load_reliability()
    collapsed = collapse_seeds(per_seed)
    per_seed.to_csv(args.output / "reliability_by_seed_recording.csv", index=False)
    collapsed.to_csv(args.output / "reliability_by_recording.csv", index=False)
    bins = bin_summary(collapsed, samples=args.bootstrap)
    bins.to_csv(args.output / "gamma_bins.csv", index=False)
    bin_summary(per_seed, samples=min(args.bootstrap, 2000), by_seed=True).to_csv(
        args.output / "gamma_bins_by_seed.csv", index=False)
    corr = correlations(collapsed, permutations=args.permutations)
    corr.to_csv(args.output / "gamma_correlations.csv", index=False)
    # Seed-specific descriptive correlations expose averaging-related sensitivity.
    seed_corr = []
    for (backbone, seed, target), group in per_seed.groupby(["backbone", "seed", "target"]):
        rho, p = spearmanr(group.gamma, group.delta_f1)
        seed_corr.append(dict(backbone=backbone, seed=seed, target=target, rho=rho, p=p))
    pd.DataFrame(seed_corr).to_csv(args.output / "gamma_correlations_by_seed.csv", index=False)
    oracle = None
    if not args.skip_oracle:
        oracle = (oracle_summary_from_frame(oracle_frame, args.output, per_seed, samples=args.bootstrap)
                  if args.archive_input else oracle_summary(args.oracle_root, args.output, per_seed, samples=args.bootstrap))
        if oracle is None:
            raise ValueError("No complete oracle measurements found; use --archive-input for the bundled results")
    protocol = dict(seeds=SEEDS, targets=TARGETS, bin_edges=EDGES.tolist(), bin_labels=BIN_LABELS,
        n_recordings_per_backbone=collapsed.groupby("backbone").size().to_dict(),
        gamma="mean recording gamma across five source training seeds",
        delta_f1="mean across seeds of recording PASF macro-F1 minus matched source-only macro-F1",
        f1_definition="repository macro-F1: sklearn average=macro, union of true/predicted classes, zero_division=0",
        ntr="fraction of recordings with seed-mean delta_F1 < -1e-12; seed_negative_mean is sensitivity",
        ci="paired recording percentile bootstrap stratified by target; bins retain observed target proportions",
        statistical_unit="recording; historical subject_id is a recording-level key, not verified participant identity; repeated-night dependence not modeled",
        bootstrap_samples=args.bootstrap, permutations=args.permutations,
        correlation="unbinned recordings; global Spearman and domain-fixed-effect partial Spearman",
        multiplicity="Holm correction across all 24 backbone/scope/outcome correlations",
        gamma_interpretation="estimated state-shared residual energy / total estimated residual energy; shared component is targeted for correction under the PASF decomposition assumption",
        limitation="gamma is an energy fraction, not a reliability coefficient; downstream association neither directly validates nor invalidates this definition",
        oracle_target_labels_used=True, oracle_is_upper_bound=False, input_provenance=provenance,
        execution_mode="archived_measurements" if args.archive_input else "upstream_experiment_outputs")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if oracle is not None:
        write_report(args.output, bins, corr, oracle)
    print(bins.loc[bins.scope.eq("pooled_recordings"), ["backbone", "gamma_bin", "n_recordings", "delta_f1_mean", "negative_mean"]].to_string(index=False))
    print(corr.loc[corr.scope.isin(["pooled_recordings", "domain_adjusted"])].to_string(index=False))
    if oracle is not None:
        print(oracle.loc[oracle.scope.eq("macro_domains"), ["backbone", "seeds", "min_state_epochs", "n_recordings", "gap_mean", "gap_low", "gap_high", "gap_fixed_gamma_mean"]].to_string(index=False))


def load_archive(root):
    """Reject incomplete or internally inconsistent copies of the locked archive."""
    paths = [root / n for n in ("reliability_by_seed_recording.csv", "oracle_by_seed_recording.csv")]
    per_seed, oracle = [pd.read_csv(p, dtype={"subject_id": str, "recording_id": str}) for p in paths]
    collapsed = collapse_seeds(per_seed)
    expected_counts = {"hmc": 146, "isruc": 112, "shhs_ahi_lt5": 329, "sleepedf": 153}
    for backbone in ROOTS:
        counts = collapsed.loc[collapsed.backbone.eq(backbone)].groupby("target").size().to_dict()
        if counts != expected_counts:
            raise ValueError(f"Incomplete archive for {backbone}: {counts}")
    if set(collapsed.backbone) != set(ROOTS) or set(oracle.seed) != {42}:
        raise ValueError("Unexpected backbone or oracle seed in the locked archive")
    expected = per_seed.loc[per_seed.seed.eq(42), [*KEYS, "seed"]]
    joined = expected.merge(oracle[[*KEYS, "seed"]], how="outer", on=[*KEYS, "seed"],
                            validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError("Oracle archive must contain all recordings, including ineligible recordings")
    numeric = per_seed[["gamma", "f1_source", "f1_predicted", "delta_f1"]].to_numpy(float)
    if not np.isfinite(numeric).all() or ((numeric[:, :3] < 0) | (numeric[:, :3] > 1)).any():
        raise ValueError("Invalid gamma or F1 value")
    np.testing.assert_allclose(per_seed.delta_f1, per_seed.f1_predicted-per_seed.f1_source, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(per_seed.seed_negative, (per_seed.delta_f1 < -TOL).astype(float))
    return per_seed, oracle, [dict(path=p.name, sha256=digest(p)) for p in paths]


if __name__ == "__main__":
    main()
