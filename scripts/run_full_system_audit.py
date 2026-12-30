from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_research_dataset import (
    CACHE_DIR,
    LARGE_UNIVERSE_BENCHMARKS,
    LARGE_UNIVERSE_HK,
    LARGE_UNIVERSE_LEVERAGED,
    LARGE_UNIVERSE_US,
    build_dataset,
    safe_filename,
)
from quant_studio.analytics.full_system_auditor import run_full_system_audit
from quant_studio.config.markets import normalize_ticker
from quant_studio.notify.feishu import send_feishu_card

FULL_REPORT_JSON = ROOT / "data" / "full_audit_report.json"
FULL_REPORT_MD = ROOT / "data" / "full_audit_summary.md"
CALIBRATED_PATH = ROOT / "data" / "calibrated_weights.json"
ARCHIVE_DIR = ROOT / "data" / "validation_reports"


def _fmt_pct(val: float | None) -> str:
    return f"{val:+.2f}%" if isinstance(val, (int, float)) else "N/A"


def _load_local_cache() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    ohlcv_map: dict[str, pd.DataFrame] = {}
    bench_map: dict[str, pd.DataFrame] = {}
    bench_set = {normalize_ticker(b) for b in LARGE_UNIVERSE_BENCHMARKS}
    all_tks = list(
        dict.fromkeys(
            [
                normalize_ticker(t)
                for t in (LARGE_UNIVERSE_BENCHMARKS + LARGE_UNIVERSE_US + LARGE_UNIVERSE_HK + LARGE_UNIVERSE_LEVERAGED)
            ]
        )
    )

    for tk in all_tks:
        p = CACHE_DIR / safe_filename(tk)
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p, index_col=0, parse_dates=True)
            if df is None or len(df) < 120:
                continue
            if tk in bench_set:
                bench_map[tk] = df
            ohlcv_map[tk] = df
        except Exception:
            continue

    return ohlcv_map, bench_map


def _apply_governed_calibration(audit: dict) -> list[str]:
    existing = {}
    if CALIBRATED_PATH.exists():
        try:
            existing = json.loads(CALIBRATED_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    notes: list[str] = []

    # 1. 双轨融合参数写回（过门禁才覆盖）
    horizon_profiles = dict(existing.get("horizon_profiles") or {})
    dual = audit["suite_1_dual_horizon_fusion"]
    for h_key, h_data in (dual.get("horizons") or {}).items():
        if h_data.get("governance_passed"):
            horizon_profiles[h_key] = {
                "updated_at_utc": audit["generated_at_utc"],
                "oos_period": h_data["oos_period"],
                "params": h_data["selected_params"],
                "oos_summary": h_data["oos_metrics"],
            }
            notes.append(f"✅ 双轨 `{h_key}` 通过门禁，已写回最优参数高原")
        else:
            notes.append(f"⏸️ 双轨 `{h_key}` 未过门禁（{'；'.join(h_data.get('governance_reasons') or [])}），保留原配置")
    existing["horizon_profiles"] = horizon_profiles

    # 2. 5 日概率预测校准参数写回
    fc = audit["suite_2_forecaster_calibration"]
    if fc.get("ok"):
        existing["forecaster_calibration"] = {
            "updated_at_utc": audit["generated_at_utc"],
            **fc["recommended_calibration"],
            "oos_directional_accuracy_pct": fc["oos_directional_accuracy_pct"],
            "avg_brier_score": fc["avg_brier_score"],
            "p10_p90_empirical_coverage_pct": fc["p10_p90_empirical_coverage_pct"],
        }
        notes.append(
            f"✅ 5日预测校准写回：sigma_scale={fc['recommended_calibration']['sigma_scale']} / "
            f"融入融合={fc['recommended_calibration']['enable_in_fusion']}"
        )

    # 3. 经典策略白名单写回
    st_tour = audit["suite_4_classic_strategy_tournament"]
    existing["strategy_whitelist"] = st_tour.get("whitelist", [])
    notes.append(f"✅ 经典策略白名单更新：{', '.join(existing['strategy_whitelist']) or '暂无过关策略'}")

    existing["last_full_audit_utc"] = audit["generated_at_utc"]
    CALIBRATED_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATED_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return notes


def _render_markdown(audit: dict, cal_notes: list[str]) -> str:
    ds = audit["dataset_summary"]
    dual = audit["suite_1_dual_horizon_fusion"]
    fc = audit["suite_2_forecaster_calibration"]
    lev = audit["suite_3_leveraged_etf_ablation"]
    st_tour = audit["suite_4_classic_strategy_tournament"]
    bm = dual.get("benchmarks_oos") or {}

    lines = [
        "# Quant Studio Pro 全系统大样本样本外体检报告",
        f"- **审计时间**：`{audit['generated_at_utc']}` ｜ **样本规模**：`{ds['total_loaded_tickers']} 只标的`（核心池 `{ds['core_stocks_for_fusion']} 只`）｜ **盲测窗口**：最近 `{ds['oos_days']}` 交易日",
    ]
    if bm:
        lines.append(
            f"- **同期买入持有基准**：SPY `{_fmt_pct(bm.get('SPY_buy_hold_pct'))}` ｜ HSI `{_fmt_pct(bm.get('HSI_buy_hold_pct'))}` ｜ 全池等权 `{_fmt_pct(bm.get('universe_equal_weight_pct'))}`（美股 `{_fmt_pct(bm.get('us_equal_weight_pct'))}` / 港股 `{_fmt_pct(bm.get('hk_equal_weight_pct'))}`）"
        )

    lines.extend(["", "## 1. 双轨融合与执行单（短期 + 中长期样本外真实盯市成绩）"])

    for h_key in ("short_term", "mid_long_term"):
        h = dual["horizons"][h_key]
        p = h["selected_params"]
        m = h["oos_metrics"]
        ab_g = h["ablation_gate_off"]
        ab_s = h["ablation_static_2r"]
        ab_pb = h.get("ablation_pullback_only")
        ab_nopb = h.get("ablation_no_pullback")
        ab_cap45 = h.get("ablation_score_capped_45")
        by_mkt = h.get("oos_by_market") or {}
        flag = "🟢 通过治理门禁" if h["governance_passed"] else "🟡 观察/未过门禁"

        score_rng = f"[{p.get('entry_score_min')}, {p.get('entry_score_max', 100.0)}]"
        pb_flag = "开启回踩" if p.get("use_pullback_filter") else "不限回踩"

        lines.extend(
            [
                f"### {h['horizon_cn']}（{flag}）",
                f"- **选中参数高原**：入场分 `{score_rng}` / `{pb_flag}` / 止损 `{p['stop_atr_mult']}ATR` / TP1 `{p['tp1_r_mult']}R` / 最长持仓 `{p['max_hold_days']}日`",
                f"- **样本外表现（原子入槽+逐日盯市）**：年化 **`{m['ann_return_pct']:+.2f}%`** ｜ 最大回撤 **`{m['max_drawdown_pct']:.2f}%`** ｜ Calmar `{m['calmar_ratio']}` ｜ 均持仓 `{m['avg_hold_days']}天` ｜ 均仓位 `{m['avg_exposure_pct']}%`",
                f"- **真实胜率与期望**：按笔 `{m['trade_win_rate_pct']}%` / 按信号日 **`{m['signal_day_win_rate_pct']}%`**（{m['signal_days']}信号日 / {m['total_trades']}笔）｜ 每笔净收益 **`{m['avg_net_ret_pct']:+.3f}%`** ｜ 盈亏比 `{m['profit_factor']}` ｜ 上/下半年 `{m['h1_return_pct']:+.1f}%` / `{m['h2_return_pct']:+.1f}%`",
                f"- **A/B 消融（风控与退出）**：关大盘门禁年化 `{ab_g['ann_return_pct']:+.2f}%` / 回撤 `{ab_g['max_drawdown_pct']:.2f}%` ｜ 改静态 2R 年化 `{ab_s['ann_return_pct']:+.2f}%` / 均笔 `{ab_s['avg_net_ret_pct']:+.3f}%`",
            ]
        )

        extra_ab = []
        if ab_cap45:
            extra_ab.append(
                f"截断>45追高区：年化 `{ab_cap45['ann_return_pct']:+.2f}%` / 均笔 `{ab_cap45['avg_net_ret_pct']:+.3f}%` / PF `{ab_cap45['profit_factor']}`"
            )
        if ab_pb and ab_nopb:
            extra_ab.append(
                f"回踩过滤 ON vs OFF：均笔 `{ab_pb['avg_net_ret_pct']:+.3f}%` vs `{ab_nopb['avg_net_ret_pct']:+.3f}%`（回撤 `{ab_pb['max_drawdown_pct']:.2f}%` vs `{ab_nopb['max_drawdown_pct']:.2f}%`）"
            )
        if extra_ab:
            lines.append(f"- **A/B 消融（防追高）**：{' ｜ '.join(extra_ab)}")

        if by_mkt:
            us_m = by_mkt.get("US") or {}
            hk_m = by_mkt.get("HK") or {}
            lines.append(
                f"- **美股 vs 港股分拆**：US `{us_m.get('total_trades', 0)}笔` (胜率 `{us_m.get('win_rate_pct', 0)}%` / 均笔 `{us_m.get('avg_net_ret_pct', 0):+.3f}%` / PF `{us_m.get('profit_factor', 0)}`) ｜ "
                f"HK `{hk_m.get('total_trades', 0)}笔` (胜率 `{hk_m.get('win_rate_pct', 0)}%` / 均笔 `{hk_m.get('avg_net_ret_pct', 0):+.3f}%` / PF `{hk_m.get('profit_factor', 0)}`)"
            )
        lines.append("")

    lines.append("## 2. 融合总分 5 档分桶单调性（样本外）")
    for b in dual.get("score_bucket_monotonicity_oos") or []:
        lines.append(
            f"- `{b['分桶']}` ({b['样本数']}条)：T+5 `{b['T+5均净收益%']}%` (胜率 {b['T+5胜率%']}%) ｜ T+20 `{b['T+20均净收益%']}%` (胜率 {b['T+20胜率%']}%)"
        )

    lines.append("")
    lines.append("## 3. 5 日概率预测模型校准审计")
    if fc.get("ok"):
        lines.append(
            f"- **测试标的**：`{fc['tickers_tested']} 只`（独立 5 日块 `{fc['total_independent_blocks']} 个`）"
        )
        lines.append(
            f"- **方向胜率**：**`{fc['oos_directional_accuracy_pct']}%`** ｜ **Brier 分数**：`{fc['avg_brier_score']}`（<0.25 有效）｜ **P10~P90 真实覆盖率**：`{fc['p10_p90_empirical_coverage_pct']}%`"
        )
        lines.append(f"- **校准结论**：{fc['verdict']}")
    else:
        lines.append(f"- {fc.get('reason')}")

    lines.append("")
    lines.append("## 4. 杠杆 / 反向 ETF 底层映射消融验证")
    if lev.get("ok"):
        lines.append(
            f"- **测试对数**：`{lev['pairs_tested']}` ｜ 独立打分 5 日均净收益 `{lev['naive_mean_5d_net_ret_pct']:+.3f}%` → 底层映射+损耗空仓 **`{lev['mapped_mean_5d_net_ret_pct']:+.3f}%`**（提升 `{lev['improvement_pct']:+.3f}%`）"
        )
    else:
        lines.append(f"- {lev.get('reason')}")

    lines.append("")
    lines.append("## 5. 6 大经典策略全池 OOS 淘汰赛")
    for r in st_tour.get("leaderboard") or []:
        lines.append(
            f"- **{r['strategy']}** [{r['status']}]：{r['oos_trades']}笔 ｜ 胜率 `{r['win_rate_pct']}%` ｜ 均净收益 **`{r['avg_net_ret_pct']:+.3f}%`** ｜ 盈亏比 `{r['profit_factor']}` ｜ 趋势市 `{r['trend_regime_avg_pct']}%` vs 震荡市 `{r['chop_regime_avg_pct']}%`（最优适配：{r['best_regime']}）"
        )

    lines.append("")
    lines.append("## 6. 自动参数写回记录")
    lines.extend([f"- {n}" for n in cal_notes])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="全系统大样本样本外验证与自动校准")
    parser.add_argument("--skip-download", action="store_true", help="直接复用本地 data/research_cache/")
    parser.add_argument("--force-download", action="store_true", help="强制重新拉取 5 年全池数据")
    parser.add_argument("--oos-days", type=int, default=252, help="样本外盲测交易日数，默认 252 (1年)")
    args = parser.parse_args()

    if not args.skip_download:
        build_dataset(period="5y", force=args.force_download)

    ohlcv_map, bench_map = _load_local_cache()
    if len(ohlcv_map) < 10:
        raise RuntimeError(f"本地数据仓有效标的过少（仅 {len(ohlcv_map)} 只），请先不带 --skip-download 运行。")

    audit = run_full_system_audit(ohlcv_map, bench_map, oos_days=args.oos_days)
    cal_notes = _apply_governed_calibration(audit)
    from quant_studio.analytics.market_split_calibrator import run_market_split_calibration
    split_cal = run_market_split_calibration(ohlcv_map, bench_map, oos_days=args.oos_days, calibrated_path=CALIBRATED_PATH)
    cal_notes.extend(split_cal.get("notes") or [])
    
    md = _render_markdown(audit, cal_notes)

    FULL_REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    FULL_REPORT_JSON.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    FULL_REPORT_MD.write_text(md + "\n", encoding="utf-8")

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    ym = datetime.now(timezone.utc).strftime("%Y-%m")
    (ARCHIVE_DIR / f"full_audit_{ym}.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n" + md + "\n")

    wh_url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    if wh_url:
        try:
            send_feishu_card(
                title="🧪 Quant Studio Pro 全系统大样本 OOS 体检与校准完成",
                markdown_body=md,
                template="green",
                webhook_url=wh_url,
                secret=os.getenv("FEISHU_WEBHOOK_SECRET", "").strip() or None,
            )
            print("[Notify] 飞书全量体检卡片已推送。")
        except Exception as exc:
            print(f"[Notify] 飞书推送失败: {exc}")


if __name__ == "__main__":
    main()
