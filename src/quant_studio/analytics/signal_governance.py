from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BucketGovernanceRule:
    bucket_key: str         # "{market}|{regime}|{signal_type}"
    samples: int
    win_rate_pct: float
    avg_ret_5d_pct: float
    rank_ic: float
    status: str             # "ACTIVE" | "THROTTLED" | "NO-TRADE"
    max_weight_mult: float  # 1.0 | 0.5 | 0.0


def annotate_correlation_clusters(
    rank_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    corr_threshold: float = 0.75,
    ticker_col: str = "代码",
) -> pd.DataFrame:
    """在批量雷达排行表上标注高相关同质化抱团标的，防止按高分买入变相重仓同一板块。"""
    if rank_df.empty or returns_df.empty or ticker_col not in rank_df.columns:
        out = rank_df.copy()
        out["抱团预警"] = "⚪ 未测"
        return out

    tickers = [t for t in rank_df[ticker_col].tolist() if t in returns_df.columns]
    corr_mat = returns_df[tickers].corr() if len(tickers) >= 2 else pd.DataFrame()

    # 并查集聚类
    parent = {t: t for t in tickers}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i, t1 in enumerate(tickers):
        for t2 in tickers[i + 1 :]:
            val = float(corr_mat.loc[t1, t2])
            if pd.notna(val) and val >= corr_threshold:
                union(t1, t2)

    clusters: dict[str, list[str]] = {}
    for t in tickers:
        clusters.setdefault(find(t), []).append(t)

    labels = []
    for tk in rank_df[ticker_col].tolist():
        if tk not in parent:
            labels.append("⚪ 样本不足")
            continue
        members = clusters[find(tk)]
        if len(members) == 1:
            labels.append("🟢 独立低相关")
        else:
            peers = [m for m in members if m != tk][:2]
            labels.append(f"🟡 同簇({len(members)}只: {','.join(peers)})")

    out = rank_df.copy()
    out["抱团预警"] = labels
    return out


def evaluate_stratified_attribution(
    audit_df: pd.DataFrame,
    min_samples: int = 12,
) -> list[BucketGovernanceRule]:
    """按 市场 × HMM状态 × 信号类型 分桶统计实盘表现，自动输出降权或 NO-TRADE 停机规则。"""
    if audit_df is None or audit_df.empty:
        return []

    df = audit_df.copy()
    if "market" not in df.columns:
        tk_col = "ticker" if "ticker" in df.columns else ("代码" if "代码" in df.columns else None)
        df["market"] = df[tk_col].astype(str).apply(lambda s: "HK" if s.upper().endswith(".HK") else "US") if tk_col else "ALL"
    if "regime" not in df.columns:
        df["regime"] = "UNKNOWN"
    if "signal_type" not in df.columns:
        df["signal_type"] = "FUSION"

    ret_col = next((c for c in ("realized_ret_5d_pct", "ret_5d_pct", "5日收益%") if c in df.columns), None)
    score_col = next((c for c in ("fusion_score", "score", "融合总分") if c in df.columns), None)
    if ret_col is None:
        return []

    df = df.dropna(subset=[ret_col])
    rules: list[BucketGovernanceRule] = []

    for (mkt, reg, sig_t), grp in df.groupby(["market", "regime", "signal_type"]):
        n = len(grp)
        rets = grp[ret_col].astype(float)
        avg_ret = float(rets.mean())
        win_rate = float((rets > 0).mean() * 100.0)

        rank_ic = 0.0
        if score_col and n >= 5 and grp[score_col].nunique() > 1:
            ic_val = grp[score_col].astype(float).corr(rets, method="spearman")
            rank_ic = float(ic_val) if pd.notna(ic_val) else 0.0

        if n < min_samples:
            status, mult = "ACTIVE", 1.0
        elif avg_ret < -1.0 and win_rate < 42.0 and rank_ic < 0.0:
            status, mult = "NO-TRADE", 0.0
        elif avg_ret < 0.0 or rank_ic < 0.02:
            status, mult = "THROTTLED", 0.5
        else:
            status, mult = "ACTIVE", 1.0

        rules.append(
            BucketGovernanceRule(
                bucket_key=f"{mkt}|{reg}|{sig_t}",
                samples=n,
                win_rate_pct=round(win_rate, 1),
                avg_ret_5d_pct=round(avg_ret, 2),
                rank_ic=round(rank_ic, 3),
                status=status,
                max_weight_mult=mult,
            )
        )

    return sorted(rules, key=lambda r: (r.max_weight_mult, -r.avg_ret_5d_pct))
