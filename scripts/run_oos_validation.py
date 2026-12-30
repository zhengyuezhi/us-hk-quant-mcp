from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

# 确保从仓库根目录执行时可导入 src/
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_studio.analytics.oos_validator import run_dual_horizon_validation
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.notify.feishu import send_feishu_card

# 默认代表性美港股核心池（覆盖科技龙头、成长股、港股核心与杠杆标的）
DEFAULT_VALIDATION_UNIVERSE = [
    "NVDA", "AAPL", "MSFT", "META", "AMZN", "GOOGL", "TSLA", "AMD", "AVGO", "QQQ",
    "0700.HK", "9988.HK", "3690.HK", "1810.HK", "1211.HK", "0981.HK", "03033.HK",
]
BENCHMARKS = ["SPY", "^HSI"]

REPORT_PATH = ROOT / "data" / "validation_report.json"
ARCHIVE_DIR = ROOT / "data" / "validation_reports"
CALIBRATED_PATH = ROOT / "data" / "calibrated_weights.json"


def _fetch_universe_data(tickers: list[str], period: str = "5y") -> tuple[dict, dict]:
    mds = MarketDataService()
    ohlcv_map = {}
    bench_map = {}

    for bm in BENCHMARKS:
        df = mds.get_ohlcv(bm, period=period, interval="1d")
        if df is not None and not df.empty:
            bench_map[bm] = df
            print(f"[Data] 基准 {bm}: {len(df)} 根日线")

    for raw_tk in tickers:
        tk = normalize_ticker(raw_tk)
        df = mds.get_ohlcv(tk, period=period, interval="1d")
        if df is not None and len(df) >= 320:
            ohlcv_map[tk] = df
            print(f"[Data] 标的 {tk}: {len(df)} 根日线")
        else:
            print(f"[Data] 跳过 {tk}: 有效日线不足 ({0 if df is None else len(df)})")

    return ohlcv_map, bench_map


def _update_calibrated_weights(report: dict) -> list[str]:
    """仅当某轨道通过治理门禁时，才将样本外稳健参数写入 calibrated_weights.json。"""
    existing = {}
    if CALIBRATED_PATH.exists():
        try:
            existing = json.loads(CALIBRATED_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    horizon_profiles = dict(existing.get("horizon_profiles") or {})
    updated_notes: list[str] = []

    for h_key, h_data in (report.get("horizons") or {}).items():
        if h_data.get("governance_passed"):
            horizon_profiles[h_key] = {
                "updated_at_utc": report["generated_at_utc"],
                "oos_period": h_data["oos_period"],
                "params": h_data["selected_params"],
                "oos_summary": {
                    "ann_return_pct": h_data["oos_metrics"]["ann_return_pct"],
                    "max_drawdown_pct": h_data["oos_metrics"]["max_drawdown_pct"],
                    "signal_day_win_rate_pct": h_data["oos_metrics"]["signal_day_win_rate_pct"],
                    "avg_net_ret_pct": h_data["oos_metrics"]["avg_net_ret_pct"],
                },
            }
            updated_notes.append(f"✅ `{h_key}` 通过治理门禁，已自动更新生产参数")
        else:
            updated_notes.append(
                f"⏸️ `{h_key}` 未过门禁（{'；'.join(h_data.get('governance_reasons') or [])}），保留旧配置"
            )

    existing["horizon_profiles"] = horizon_profiles
    existing["last_oos_audit_utc"] = report["generated_at_utc"]
    CALIBRATED_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATED_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return updated_notes


def _format_summary_markdown(report: dict, update_notes: list[str]) -> str:
    lines = [
        f"**📅 样本外审计时间**：`{report['generated_at_utc']}` ｜ **有效标的**：`{report['universe_count']} 只`",
        f"**💰 扣费口径**：美股往返 `{report['cost_model']['us_roundtrip_pct']:.2f}%` / 港股往返 `{report['cost_model']['hk_roundtrip_pct']:.2f}%`（T+1 开盘成交）",
        "",
    ]

    for h_key in ("short_term", "mid_long_term"):
        h = report["horizons"][h_key]
        m = h["oos_metrics"]
        ab_g = h["ablation_gate_off"]
        ab_s = h["ablation_static_2r"]
        status = "🟢 通过门禁" if h["governance_passed"] else "🟡 观察/未过门禁"
        lines.extend(
            [
                f"**{h['horizon_cn']}（{status}）**",
                f"- 样本外区间：`{h['oos_period']}`｜选中参数：入场分≥`{h['selected_params']['entry_score_min']}` / 止损`{h['selected_params']['stop_atr_mult']}ATR` / 最长持仓`{h['selected_params']['max_hold_days']}日`",
                f"- 核心成绩：年化 **`{m['ann_return_pct']:+.2f}%`**｜最大回撤 **`{m['max_drawdown_pct']:.2f}%`**｜Calmar `{m['calmar_ratio']}`｜均持仓 `{m['avg_hold_days']}天`",
                f"- 真实胜率：按笔 `{m['trade_win_rate_pct']}%` / 按信号日 **`{m['signal_day_win_rate_pct']}%`**（{m['signal_days']} 日 / {m['total_trades']} 笔）｜每笔净收益 **`{m['avg_net_ret_pct']:+.3f}%`**｜上下半年 `{m['h1_return_pct']:+.1f}%` / `{m['h2_return_pct']:+.1f}%`",
                f"- A/B 门禁对比：关大盘门禁回撤 `{ab_g['max_drawdown_pct']:.2f}%`（年化 `{ab_g['ann_return_pct']:+.2f}%`）｜改静态 2R 年化 `{ab_s['ann_return_pct']:+.2f}%`",
                "",
            ]
        )

    lines.append("**📊 5档分桶单调性（样本外 T+5 / T+20 均净收益）**")
    for b in report.get("score_bucket_monotonicity_oos") or []:
        lines.append(f"- `{b['分桶']}` ({b['样本数']}条)：T+5 `{b['T+5均净收益%']}%` (胜率 {b['T+5胜率%']}%) ｜ T+20 `{b['T+20均净收益%']}%` (胜率 {b['T+20胜率%']}%)")

    lines.append("")
    lines.append("**🛡️ 自动校准结果**")
    lines.extend([f"- {n}" for n in update_notes])
    return "\n".join(lines)


def main() -> None:
    raw_env = os.getenv("QS_VALIDATION_TICKERS", "").strip()
    tickers = [x.strip() for x in raw_env.split(",") if x.strip()] if raw_env else DEFAULT_VALIDATION_UNIVERSE

    ohlcv_map, bench_map = _fetch_universe_data(tickers, period="5y")
    report = run_dual_horizon_validation(ohlcv_map, bench_map, oos_days=252)

    # 1. 落盘最新报告与月度历史快照（支持随时回滚）
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    ym = datetime.now(timezone.utc).strftime("%Y-%m")
    (ARCHIVE_DIR / f"{ym}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 2. 按治理门禁更新 calibrated_weights.json
    update_notes = _update_calibrated_weights(report)
    md = _format_summary_markdown(report, update_notes)
    print("\n" + md + "\n")

    # 3. 可选推送飞书月度模型体检卡片
    wh_url = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
    if wh_url:
        try:
            send_feishu_card(
                title="🧪 Quant Studio Pro 双轨样本外模型体检报告",
                markdown_body=md,
                template="green" if any(h["governance_passed"] for h in report["horizons"].values()) else "orange",
                webhook_url=wh_url,
                secret=os.getenv("FEISHU_WEBHOOK_SECRET", "").strip() or None,
            )
            print("[Notify] 飞书体检报告已推送。")
        except Exception as exc:
            print(f"[Notify] 飞书推送失败（不影响报告落盘）: {exc}")


if __name__ == "__main__":
    main()
