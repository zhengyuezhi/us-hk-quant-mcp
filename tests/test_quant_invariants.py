import numpy as np
import pandas as pd
import pytest

from quant_studio.analytics.hmm_regime import GaussianHMMRegime
from quant_studio.analytics.hrp import compute_hrp_weights
from quant_studio.analytics.institutional_sizing import compute_psr_dsr
from quant_studio.analytics.oos_validator import _compute_point_in_time_features
from quant_studio.portfolio.pretrade_risk import run_historical_stress_tests, simulate_pretrade_impact


def _synthetic_ohlcv(n: int = 360, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    rets = rng.normal(0.0005, 0.015, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_ = np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, 0.002, size=n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.005, 0.003, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.005, 0.003, size=n)))
    vol = rng.integers(500_000, 3_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )


def test_oos_point_in_time_features_strictly_causal() -> None:
    """扰动未来 K 线后，历史任意时点的 signal_score 与 mid_long_score 必须完全不变（零前视泄漏）。"""
    df_orig = _synthetic_ohlcv(320, seed=7)
    cutoff = 250

    df_perturbed = df_orig.copy()
    df_perturbed.iloc[cutoff:, df_perturbed.columns.get_loc("Close")] *= 2.5
    df_perturbed.iloc[cutoff:, df_perturbed.columns.get_loc("High")] *= 2.6
    df_perturbed.iloc[cutoff:, df_perturbed.columns.get_loc("Low")] *= 2.4
    df_perturbed.iloc[cutoff:, df_perturbed.columns.get_loc("Volume")] *= 10.0

    f_orig = _compute_point_in_time_features(df_orig)
    f_pert = _compute_point_in_time_features(df_perturbed)

    pd.testing.assert_series_equal(
        f_orig["signal_score"].iloc[:cutoff],
        f_pert["signal_score"].iloc[:cutoff],
        check_exact=True,
    )
    pd.testing.assert_series_equal(
        f_orig["mid_long_score"].iloc[:cutoff],
        f_pert["mid_long_score"].iloc[:cutoff],
        check_exact=True,
    )


def test_hmm_expanding_mode_strictly_causal() -> None:
    """HMM expanding 模式下，修改未来行情不得改变历史区间的状态概率与仓位系数。"""
    df_orig = _synthetic_ohlcv(340, seed=11)
    cutoff_idx = 300
    cutoff_date = df_orig.index[cutoff_idx - 1]

    df_perturbed = df_orig.copy()
    df_perturbed.iloc[cutoff_idx:, df_perturbed.columns.get_loc("Close")] *= 0.4

    hmm = GaussianHMMRegime(min_train_days=200, refit_every=21)
    res_orig = hmm.fit_predict_from_df(df_orig, symbol="TEST", causal_mode="expanding")
    res_pert = hmm.fit_predict_from_df(df_perturbed, symbol="TEST", causal_mode="expanding")

    h_orig = res_orig.history_df.loc[:cutoff_date]
    h_pert = res_pert.history_df.loc[:cutoff_date]
    assert len(h_orig) > 50
    pd.testing.assert_frame_equal(h_orig, h_pert, check_exact=True)


def test_hrp_weights_penalize_correlated_cluster() -> None:
    """HRP 权重和必须为 1 且非负，并给高度相关的抱团板块分配显著低于等权的权重。"""
    rng = np.random.default_rng(123)
    n = 300
    factor = rng.normal(0.0, 0.02, size=n)
    rets = pd.DataFrame(
        {
            "TECH_A": factor + rng.normal(0.0, 0.004, size=n),
            "TECH_B": factor + rng.normal(0.0, 0.004, size=n),
            "TECH_C": factor + rng.normal(0.0, 0.004, size=n),
            "DEFENSIVE": rng.normal(0.0, 0.02, size=n),
        }
    )
    w = compute_hrp_weights(rets)
    assert w.sum() == pytest.approx(1.0, abs=1e-9)
    assert (w > 0).all()
    # 3 只高度抱团科技股合计权重应低于等权 0.75，且 HRP 组合方差应严格低于等权组合方差
    assert w["DEFENSIVE"] > 0.25
    assert (w["TECH_A"] + w["TECH_B"] + w["TECH_C"]) < 0.75
    cov = rets.cov().to_numpy()
    w_hrp_arr = w.to_numpy()
    w_eq_arr = np.full(len(w), 1.0 / len(w))
    assert float(w_hrp_arr @ cov @ w_hrp_arr) < float(w_eq_arr @ cov @ w_eq_arr)


def test_psr_dsr_multiple_testing_penalty() -> None:
    """试参次数 n_trials 越多，扣除多重检验偏差后的 DSR 必须严格下降。"""
    rng = np.random.default_rng(99)
    daily_ret = pd.Series(rng.normal(0.0012, 0.01, size=252))

    r1 = compute_psr_dsr(daily_ret, n_trials=1)
    r50 = compute_psr_dsr(daily_ret, n_trials=50)

    assert r1.ann_sharpe > 1.0
    assert r1.psr_pct == r1.dsr_pct
    assert r50.dsr_pct < r1.dsr_pct
    assert r1.min_trl_years is not None and r1.min_trl_years > 0


def test_pretrade_risk_correlation_alert_and_stress_tests() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", periods=120)
    base = rng.normal(0.0, 0.02, size=120)
    returns_df = pd.DataFrame(
        {
            "NVDA": base,
            "AMD": base * 0.95 + rng.normal(0.0, 0.003, size=120),
        },
        index=dates,
    )
    bench = pd.Series(base * 0.6, index=dates)

    rep = simulate_pretrade_impact(
        returns_df=returns_df,
        existing_notionals_usd={"NVDA": 50_000.0},
        candidate_ticker="AMD",
        candidate_notional_usd=20_000.0,
        bench_ret=bench,
    )
    assert rep.max_corr_with_existing >= 0.80
    assert "高度抱团风险" in rep.verdict

    stresses = run_historical_stress_tests(
        notionals_usd={"NVDA": 50_000.0, "0700.HK": 30_000.0},
        betas_by_ticker={"NVDA": 1.4, "0700.HK": 1.1},
    )
    assert len(stresses) == 4
    assert all(s.estimated_pnl_usd < 0 for s in stresses)


def test_black_swan_weekend_session_and_clustering_invariants():
    from datetime import datetime, timezone
    from quant_studio.data.geo_politics import (
        _cluster_event_intensity,
        _compute_institutional_stress,
        _continuous_position_haircut,
        detect_market_session,
    )

    sat_utc = datetime(2027, 1, 2, 10, 0, tzinfo=timezone.utc)
    assert detect_market_session(sat_utc) == "WEEKEND_CLOSED"

    # 3 家媒体转载同一伊朗袭击事件：聚类为 1 类事件，不应虚增 3 倍烈度
    iran_3 = [
        {"title": "Iran launches missile strike near Strait of Hormuz", "source": "Reuters", "_age_h": "30"},
        {"title": "伊朗向霍尔木兹海峡周边发动导弹袭击", "source": "金十数据", "_age_h": "30"},
        {"title": "中东局势升级：伊朗导弹打击引发油价担忧", "source": "新浪财经", "_age_h": "30"},
    ]
    intensity, n_clusters = _cluster_event_intensity(iran_3, 1.15, session_state="WEEKEND_CLOSED")
    assert n_clusters == 1
    assert 1.15 <= intensity <= 1.60  # 周末冻结衰减 + 多源确认上限 +30%，绝非 3.45

    # 周末休市出现未定价地缘突发：绝不可锁死 NORMAL，必须至少 ELEVATED 且标注未定价事件
    score, level, haircut, summary, freeze_new, audit_req, unpriced = _compute_institutional_stress(
        trump_alerts=[],
        macro_alerts=[],
        swan_alerts=iran_3,
        cross_boost=0,
        vix_val=17.5,
        vix_chg_pct=0.0,
        session_state="WEEKEND_CLOSED",
        btc_24h_chg_pct=-1.0,
        vix_stale=True,
    )
    assert level in ("ELEVATED", "HIGH_ALERT")
    assert unpriced == 1
    assert "未定价" in summary
    assert haircut <= 0.85

    # 周末多事件 + BTC 24h 暴跌 -5.5%：升级 HIGH_ALERT + 冻结新开仓 + 存量体检
    swan_2 = iran_3 + [{"title": "Major US regional bank failure triggers liquidity crisis", "source": "Bloomberg", "_age_h": "6"}]
    s2, l2, h2, _, f2, a2, u2 = _compute_institutional_stress(
        trump_alerts=[],
        macro_alerts=[],
        swan_alerts=swan_2,
        cross_boost=25,
        vix_val=17.5,
        session_state="WEEKEND_CLOSED",
        btc_24h_chg_pct=-5.5,
        vix_stale=True,
    )
    assert l2 == "HIGH_ALERT"
    assert f2 is True and a2 is True and u2 == 2 and h2 <= 0.55

    # 连续仓位折算单调平滑
    assert _continuous_position_haircut(30) == 1.0
    assert 0.50 < _continuous_position_haircut(60) < 0.90
    assert _continuous_position_haircut(80) == 0.50
    assert _continuous_position_haircut(100) == 0.35


def test_hk_fundamental_quality_continuous_without_cliff():
    from unittest.mock import patch
    from quant_studio.analytics.fundamental_quality import evaluate_fundamental_quality
    from quant_studio.data.fundamentals import FundamentalProfile

    p_lo = FundamentalProfile(ticker="0700.HK", pe_ttm=17.9, pb=2.2, roe_pct=15.0, dividend_yield_pct=3.95)
    p_hi = FundamentalProfile(ticker="0700.HK", pe_ttm=18.1, pb=2.2, roe_pct=15.0, dividend_yield_pct=4.05)
    with patch("quant_studio.analytics.fundamental_quality.fetch_fundamental_profile", side_effect=[p_lo, p_hi]):
        r_lo = evaluate_fundamental_quality("0700.HK")
        r_hi = evaluate_fundamental_quality("0700.HK")
    # 消除 18 PE 与 4% 股息悬崖：微小变动不会导致 >2 分跳变
    assert abs(r_lo.quality_score - r_hi.quality_score) < 1.5


def test_long_short_engine_invariants():
    from quant_studio.analytics.long_short_engine import (
        _pick_inverse_etf,
        audit_short_hard_gates,
        compute_macro_ls_allocation,
    )

    # 1. Muse 验收项 1：极端超卖 (RSI<25 或 5日暴跌<=-15%) / 低价股 / 临近财报 / 缺流动性 必须 Fail-Closed 拦截
    ok_oversold, r_over, _ = audit_short_hard_gates(
        ticker="NVDA", last_price=120.0, adv20_local=5e9, market_cap_b=3000.0,
        rsi14=21.0, ret_5d_pct=-8.0, days_to_earnings=30,
    )
    assert not ok_oversold and any("OVERSOLD" in r for r in r_over)

    ok_crash, r_cr, _ = audit_short_hard_gates(
        ticker="AMD", last_price=100.0, adv20_local=1e9, market_cap_b=150.0,
        rsi14=32.0, ret_5d_pct=-16.5, days_to_earnings=30,
    )
    assert not ok_crash and any("CRASH_REBOUND" in r for r in r_cr)

    ok_earn, r_er, _ = audit_short_hard_gates(
        ticker="INTC", last_price=25.0, adv20_local=8e8, market_cap_b=100.0,
        rsi14=42.0, ret_5d_pct=-4.0, days_to_earnings=4,
    )
    assert not ok_earn and any("EARNINGS_GAP" in r for r in r_er)

    ok_missing, r_ms, _ = audit_short_hard_gates(
        ticker="0700.HK", last_price=350.0, adv20_local=None, market_cap_b=None,
        rsi14=40.0, ret_5d_pct=-3.0, days_to_earnings=None,
    )
    assert not ok_missing and any("FAIL_CLOSED" in r for r in r_ms)

    ok_good, r_gd, borrow = audit_short_hard_gates(
        ticker="INTC", last_price=25.0, adv20_local=5e8, market_cap_b=100.0,
        rsi14=38.0, ret_5d_pct=-4.5, days_to_earnings=45,
    )
    assert ok_good and not r_gd and borrow == "US_LARGE_CAP_ETB_EST"

    # 2. Muse 验收项 2：HIGH_ALERT 下做多冻结且方向性空头单票上限砍半 (4.0% -> 2.0%)，存量对冲放行全额
    alloc_norm = compute_macro_ls_allocation(
        stress_score=30, risk_level="NORMAL", freeze_new_entries=False,
        rule_position_mult=1.0, geo_haircut=1.0,
    )
    alloc_high = compute_macro_ls_allocation(
        stress_score=73, risk_level="HIGH_ALERT", freeze_new_entries=True,
        rule_position_mult=0.5, geo_haircut=0.55,
    )
    assert alloc_norm["long_frozen"] is False
    assert alloc_high["long_frozen"] is True
    assert alloc_high["base_single_long_cap_pct"] == 0.0
    assert alloc_high["base_single_directional_short_cap_pct"] == alloc_norm["base_single_directional_short_cap_pct"] * 0.5
    assert alloc_high["base_single_hedge_cap_pct"] >= 8.0

    # 3. Muse 验收项 3：反向 ETF 必须带每日重置杠杆损耗警告
    etf_semi = _pick_inverse_etf("NVDA", "AI_HARDWARE_SEMI")
    etf_hk = _pick_inverse_etf("0700.HK", "PLATFORM_INTERNET")
    assert etf_semi["ticker"] == "SOXS" and "杠杆损耗" in etf_semi["decay_warning"]
    assert etf_hk["ticker"] == "7552.HK" and "杠杆损耗" in etf_hk["decay_warning"]


def test_realtime_black_swan_alert_state_machine_and_4_locks(tmp_path):
    from types import SimpleNamespace
    from quant_studio.ops.realtime_alert_engine import (
        RealtimeBlackSwanAlertEngine,
        apply_hysteresis_level,
        next_patrol_interval_sec,
    )

    # 1. 迟滞带测试：HIGH_ALERT 降至 66 分不降级（防 68~72 抖动），降至 60 分才降回 ELEVATED
    assert apply_hysteresis_level(raw_level="ELEVATED", stress_score=66, prev_level="HIGH_ALERT") == "HIGH_ALERT"
    assert apply_hysteresis_level(raw_level="ELEVATED", stress_score=60, prev_level="HIGH_ALERT") == "ELEVATED"
    assert next_patrol_interval_sec("HIGH_ALERT") == 300
    assert next_patrol_interval_sec("ELEVATED") == 600
    assert next_patrol_interval_sec("NORMAL") == 900

    eng = RealtimeBlackSwanAlertEngine(
        max_global_per_hour=4,
        max_global_per_day=12,
        max_muse_per_hour=3,
        audit_log_path=tmp_path / "audit.jsonl",
    )
    t0 = 1_700_000_000.0
    mk = lambda sc, lv, frz, unp=0: SimpleNamespace(
        stress_score=sc, risk_level=lv, freeze_new_entries=frz,
        existing_position_audit_required=(sc >= 70), unpriced_events_count=unp,
        position_haircut=0.55 if sc >= 70 else 1.0, session_state="WEEKEND_CLOSED",
        data_freshness={}, black_swan_alerts=[{"title": "Hormuz escort halted"}],
    )

    # 2. v6.2.1 降噪校验：即使冷启动就是 HIGH_ALERT（如 Render 发版重启）也不推送；仅重大状态迁移才推
    eng_cold = RealtimeBlackSwanAlertEngine(audit_log_path=tmp_path / "audit_cold.jsonl")
    rc0 = eng_cold.evaluate_snapshot(mk(73, "HIGH_ALERT", True, 1), now=t0, dry_run=True)
    assert rc0["pushed"] is False and rc0["reason"] == "BASELINE_INITIALIZED"
    # 同等级下小幅跳变 (+10 < 15) 或事件聚类 1->2 抖动不推送
    rc1 = eng_cold.evaluate_snapshot(mk(83, "HIGH_ALERT", True, 2), now=t0 + 300, dry_run=True)
    assert rc1["pushed"] is False and rc1["reason"] == "NO_MATERIAL_CHANGE"
    # 休市时段 BTC 3.2% 异动触发推送（开市时段需 >=5%）
    mk_btc = lambda bchg, sess: SimpleNamespace(
        stress_score=73, risk_level="HIGH_ALERT", freeze_new_entries=True,
        existing_position_audit_required=True, unpriced_events_count=1,
        position_haircut=0.55, session_state=sess,
        data_freshness={"btc_24h_chg_pct": bchg}, black_swan_alerts=[{"title": "BTC shock"}],
    )
    eng_btc = RealtimeBlackSwanAlertEngine(audit_log_path=tmp_path / "audit_btc.jsonl")
    eng_btc.evaluate_snapshot(mk_btc(0.0, "WEEKEND_CLOSED"), now=t0, dry_run=True)
    assert eng_btc.evaluate_snapshot(mk_btc(-3.2, "WEEKEND_CLOSED"), now=t0 + 300, dry_run=True)["pushed"] is True
    eng_btc_open = RealtimeBlackSwanAlertEngine(audit_log_path=tmp_path / "audit_btc_open.jsonl")
    eng_btc_open.evaluate_snapshot(mk_btc(0.0, "US_OPEN"), now=t0, dry_run=True)
    assert eng_btc_open.evaluate_snapshot(mk_btc(-3.2, "US_OPEN"), now=t0 + 300, dry_run=True)["pushed"] is False

    # 3. 冷启动 NORMAL 不推送；升级 ELEVATED 立即推；同状态小波动不推；降级解除推送
    r0 = eng.evaluate_snapshot(mk(30, "NORMAL", False), now=t0, dry_run=True)
    assert r0["pushed"] is False and r0["reason"] == "BASELINE_INITIALIZED"
    r1 = eng.evaluate_snapshot(mk(58, "ELEVATED", True, 1), now=t0 + 60, dry_run=True)
    assert r1["pushed"] is True
    r2 = eng.evaluate_snapshot(mk(60, "ELEVATED", True, 1), now=t0 + 120, dry_run=True)
    assert r2["pushed"] is False and r2["reason"] == "NO_MATERIAL_CHANGE"
    r3 = eng.evaluate_snapshot(mk(74, "HIGH_ALERT", True, 2), now=t0 + 180, dry_run=True)
    assert r3["pushed"] is True and r3["effective_level"] == "HIGH_ALERT"
    r4 = eng.evaluate_snapshot(mk(35, "NORMAL", False, 0), now=t0 + 240, dry_run=True)
    assert r4["pushed"] is True and r4["effective_level"] == "NORMAL"

    # 3. 方案 B 四道锁校验：非法类别/无链接拦截 + 共享去重指纹 + Muse 限流
    bad_url = eng.push_muse_first_report(
        event_category="GEOPOLITICAL_WAR", severity="CRITICAL", relation="NEW_EVENT",
        headline="Official Pentagon confirms naval escort halt", source_url="not-a-url", now=t0 + 300, dry_run=True,
    )
    assert bad_url["pushed"] is False and "MISSING_SOURCE_URL" in bad_url["error"]

    ok_muse = eng.push_muse_first_report(
        event_category="ENERGY_STRAIT_SHOCK", severity="CRITICAL", relation="NEW_EVENT",
        headline="Official confirmation: Hormuz commercial vessel escort suspended",
        source_url="https://www.reuters.com/world/middle-east/hormuz-test",
        event_cluster_id="hormuz_escort_01", now=t0 + 310, dry_run=True,
    )
    assert ok_muse["pushed"] is False and ok_muse["dry_run"] is True and ok_muse["reason"] == "DRY_RUN_OK"
    dup_muse = eng.push_muse_first_report(
        event_category="ENERGY_STRAIT_SHOCK", severity="CRITICAL", relation="NEW_EVENT",
        headline="Official confirmation: Hormuz commercial vessel escort suspended",
        source_url="https://www.reuters.com/world/middle-east/hormuz-test",
        event_cluster_id="hormuz_escort_01", now=t0 + 320, dry_run=True,
    )
    assert dup_muse["pushed"] is False and "DEDUPE" in dup_muse["reason"]
    assert (tmp_path / "audit.jsonl").exists()


def test_us_hk_market_separation_caps_and_pairs_invariants():
    from quant_studio.analytics.long_short_engine import (
        build_same_chain_pairs,
        compute_market_specific_caps,
        compute_portfolio_hedge_by_market,
    )
    import numpy as np
    import pandas as pd

    # 1. SPY 高波防御 (0.82) vs HSI 低波多头 (1.00) -> 美股上限必须严格低于港股上限
    caps = compute_market_specific_caps(
        rule_position_mult=0.50,
        geo_haircut=0.69,
        spy_hmm_mult=0.82,
        hsi_hmm_mult=1.00,
    )
    assert caps["US"]["cap_pct"] < caps["HK"]["cap_pct"]
    assert caps["US"]["currency"] == "USD" and caps["HK"]["currency"] == "HKD"

    # 2. 跨市场配对（多 US NVDA 空 HK 0981.HK）必须被禁止，即使同产业链高相关
    idx = pd.date_range("2025-01-01", periods=100, freq="B")
    base = 100.0 * np.exp(np.cumsum(np.random.default_rng(7).normal(0, 0.015, 100)))
    ohlcv = {
        "NVDA": pd.DataFrame({"Close": base}, index=idx),
        "0981.HK": pd.DataFrame({"Close": base * 0.5}, index=idx),
    }
    pairs = build_same_chain_pairs(
        [{"ticker": "NVDA", "market": "US", "chain_id": "AI_HARDWARE_SEMI", "fusion_score": 50.0}],
        [{"ticker": "0981.HK", "market": "HK", "chain_id": "AI_HARDWARE_SEMI", "short_score": 70.0}],
        ohlcv,
    )
    assert pairs == []

    # 3. 仅有美股持仓时，港股对冲块必须返回 has_holdings=False（绝不串市场/串货币）
    hedges = compute_portfolio_hedge_by_market([{"ticker": "VRT", "shares": 1.0, "price": 180.0}])
    assert hedges["US"]["has_holdings"] is True and hedges["US"]["currency"] == "USD"
    assert hedges["HK"]["has_holdings"] is False and hedges["HK"]["currency"] == "HKD"


def test_ui_modules_import_and_compile_smoke():
    """v5.9.2 杜绝 UI 模块导入崩溃（如 theme.py NameError）：强制校验 theme / shared_cache 导入及全部 7 个页面语法编译。"""
    from pathlib import Path
    import quant_studio.ui.theme as _th
    import quant_studio.ui.shared_cache as _sc

    assert hasattr(_th, "render_split_market_dataframe")
    assert hasattr(_th, "render_buy_list_matrix")
    assert hasattr(_sc, "cached_fusion_evaluate")

    ui_root = Path("src/quant_studio/ui")
    page_files = [ui_root / "Home.py", *sorted((ui_root / "pages").glob("*.py"))]
    assert len(page_files) >= 7
    for pf in page_files:
        src = pf.read_text(encoding="utf-8")
        compile(src, str(pf), "exec")


def test_feishu_structured_card_design_system():
    from quant_studio.notify.feishu import build_feishu_structured_card_payload

    # 1. 行情卡：最多 3 标签 + 3 列 KPI column_set + 灰字观察区 + 深链按钮 + note 页脚
    mkt = build_feishu_structured_card_payload(
        title="⛔ [港股 HK] 盘前做多 Top-10（已冻结）",
        template="red",
        tags=[("HK", "blue"), ("FREEZE", "red"), ("ELEVATED", "orange"), ("EXTRA", "neutral")],
        headline="**⛔ 今日冻结新开仓**",
        kpis=[("63/100", "压力"), ("34%", "上限"), ("⛔ 冻结", "新开仓")],
        sections=[{"title": "👀 观察梯队 · 0%", "body": "- 0941.HK 中国移动", "muted": True}],
        buttons=[("打开多空实验室", "https://example.com/lab", "primary")],
    )
    hdr = mkt["card"]["header"]
    assert hdr["template"] == "red"
    assert len(hdr["text_tag_list"]) == 3
    el_tags = [e["tag"] for e in mkt["card"]["elements"]]
    assert "column_set" in el_tags and "action" in el_tags and "note" in el_tags
    assert any("<font color='grey'>" in str(e.get("content", "")) for e in mkt["card"]["elements"] if e["tag"] == "markdown")

    # 2. 2FA 验证码极简卡：indigo + 无标签 + 无 KPI + 无按钮
    otp = build_feishu_structured_card_payload(
        title="🔐 登录一次性授权码",
        template="indigo",
        tags=[("SHOULD_NOT_APPEAR", "red")],
        headline="本次登录验证码：**123456**",
        kpis=[("5m", "有效")],
        buttons=[("禁止按钮", "https://example.com", "primary")],
        minimal_mode=True,
    )
    assert otp["card"]["header"]["template"] == "indigo"
    assert "text_tag_list" not in otp["card"]["header"]
    otp_tags = [e["tag"] for e in otp["card"]["elements"]]
    assert "column_set" not in otp_tags and "action" not in otp_tags
