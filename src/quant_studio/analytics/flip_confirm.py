from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class FlipConfirmation:
    stage: str           # "confirmed_bull" | "confirmed_bear" | "intrabar_preview" | "continuation"
    label: str           # 展示文案
    is_confirmed: bool   # 是否已由上一根收盘K线确认
    allow_alert: bool    # 是否建议触发飞书/交易级告警


def evaluate_flip_confirmation(dir_rep: Any) -> FlipConfirmation:
    """区分未收盘K线的盘中预警与已闭合K线的确认换挡。"""
    df = getattr(dir_rep, "df", None)
    if df is None or len(df) < 3 or "st_dir" not in df.columns:
        return FlipConfirmation(
            stage="continuation",
            label="⚪ 趋势延续/样本不足",
            is_confirmed=False,
            allow_alert=False,
        )

    curr_dir = int(df["st_dir"].iloc[-1])
    prev_dir = int(df["st_dir"].iloc[-2])
    prev2_dir = int(df["st_dir"].iloc[-3])

    if curr_dir != prev_dir:
        direction = "空转多" if curr_dir == 1 else "多转空"
        return FlipConfirmation(
            stage="intrabar_preview",
            label=f"🟡 盘中预警·{direction}（当前K线未收盘，防假突破）",
            is_confirmed=False,
            allow_alert=False,
        )

    if prev_dir != prev2_dir and curr_dir == prev_dir:
        if curr_dir == 1:
            return FlipConfirmation(
                stage="confirmed_bull",
                label="🟢 收盘确认·空转多（换挡有效）",
                is_confirmed=True,
                allow_alert=True,
            )
        return FlipConfirmation(
            stage="confirmed_bear",
            label="🔴 收盘确认·多转空（换挡有效）",
            is_confirmed=True,
            allow_alert=True,
        )

    trend = "📈 多头趋势延续" if curr_dir == 1 else "📉 空头趋势延续"
    return FlipConfirmation(
        stage="continuation",
        label=trend,
        is_confirmed=False,
        allow_alert=False,
    )
