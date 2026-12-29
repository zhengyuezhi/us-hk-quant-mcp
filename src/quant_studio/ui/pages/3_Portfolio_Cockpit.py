import base64
import json
from pathlib import Path
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

from quant_studio.analytics.institutional_sizing import (
    compute_institutional_position_size,
    decompose_risk_and_hedges,
    fetch_upcoming_earnings_days,
)
from quant_studio.analytics.portfolio_risk import evaluate_portfolio_risk
from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.notify.feishu import send_feishu_card
from quant_studio.ui.shared_cache import get_secret, render_admin_gate, render_glossary_and_disclaimer
from quant_studio.ui.theme import inject_terminal_theme, render_page_header, style_terminal_chart

st.set_page_config(page_title="Portfolio Cockpit · 持仓与风控中心", page_icon="💼", layout="wide")
inject_terminal_theme()

PORTFOLIO_LOCAL = Path("data/paper_portfolio.json")
GITHUB_PORTFOLIO_PATH = "data/paper_portfolio.json"


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_fx_rates() -> dict[str, float]:
    """拉取 USD 兑 HKD / CNY 实时汇率，异常时自动回退合理默认汇率。"""
    rates = {"USD": 1.0, "HKD": 7.78, "CNY": 7.25}
    for code, sym in [("HKD", "HKD=X"), ("CNY", "CNY=X")]:
        try:
            df = yf.download(sym, period="5d", progress=False, threads=False)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                val = float(df["Close"].dropna().iloc[-1])
                if val > 1.0:
                    rates[code] = round(val, 4)
        except Exception:
            pass
    return rates


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_earnings_days(sym: str) -> tuple[int | None, str | None]:
    """缓存财报日历探测 1 小时，避免拖动滑块触发频繁请求。"""
    return fetch_upcoming_earnings_days(sym)


def _load_portfolio_initial() -> list[dict]:
    token, repo, branch = get_secret("GITHUB_TOKEN"), get_secret("GITHUB_REPO"), get_secret("GITHUB_BRANCH", "main")
    if token and repo:
        url = f"https://api.github.com/repos/{repo}/contents/{GITHUB_PORTFOLIO_PATH}?ref={branch}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "QuantStudioPro/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = json.loads(base64.b64decode(data["content"]).decode("utf-8"))
            return raw.get("holdings", [])
        except Exception:
            pass

    if PORTFOLIO_LOCAL.exists():
        try:
            raw = json.loads(PORTFOLIO_LOCAL.read_text(encoding="utf-8"))
            return raw.get("holdings", [])
        except Exception:
            pass

    return [
        {"ticker": "NVDA", "shares": 20.0, "avg_cost": 125.0},
        {"ticker": "0700.HK", "shares": 100.0, "avg_cost": 400.0},
    ]


def _save_portfolio_to_github(holdings: list[dict]) -> tuple[bool, str]:
    payload_str = json.dumps({"holdings": holdings}, ensure_ascii=False, indent=2) + "\n"
    PORTFOLIO_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    PORTFOLIO_LOCAL.write_text(payload_str, encoding="utf-8")

    token, repo, branch = get_secret("GITHUB_TOKEN"), get_secret("GITHUB_REPO"), get_secret("GITHUB_BRANCH", "main")
    if not token or not repo:
        return False, "未配置 GITHUB_TOKEN / GITHUB_REPO，仅保存在当前会话。"

    url = f"https://api.github.com/repos/{repo}/contents/{GITHUB_PORTFOLIO_PATH}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
        "User-Agent": "QuantStudioPro/1.0",
    }
    sha = None
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{url}?ref={branch}", headers=headers), timeout=8) as resp:
            sha = json.loads(resp.read().decode("utf-8")).get("sha")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            return False, f"读取仓库失败 (HTTP {exc.code})"

    body = {
        "message": "chore(portfolio): sync paper portfolio from Cockpit UI",
        "content": base64.b64encode(payload_str.encode("utf-8")).decode("ascii"),
        "branch": branch,
    }
    if sha:
        body["sha"] = sha
    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="PUT")
        with urllib.request.urlopen(req, timeout=10):
            return True, "已同步写入 GitHub `data/paper_portfolio.json`（盘后 18:30/18:45 自动生效）"
    except Exception as exc:
        return False, f"写入 GitHub 失败: {exc}"


# 初始化会话账本（外部访客互不干扰）
if "cockpit_holdings" not in st.session_state:
    st.session_state["cockpit_holdings"] = _load_portfolio_initial()

fx_rates = _fetch_fx_rates()

render_page_header(
    title="Portfolio Cockpit · 多币种持仓与买方风控中心",
    subtitle="USD/HKD/CNY 实时汇率 · 2×ATR 止损 · VaR/CVaR · MCTR 风险贡献 · Beta 对冲单 · 财报静默门禁",
    badge_text=f"汇率 USD/HKD {fx_rates['HKD']} · USD/CNY {fx_rates['CNY']}",
    badge_level="green",
)

# ==================== 侧边栏：账本管理 + 访客/管理员权限控制 ====================
with st.sidebar:
    st.subheader("💱 估值与权限设置")
    display_ccy = st.selectbox("统一折算币种", ["USD", "HKD", "CNY"], index=0)
    is_admin = render_admin_gate(sidebar_key="cockpit_admin_pwd")

    st.markdown("---")
    st.subheader("➕ 添加 / 更新持仓")
    in_tk = st.text_input("股票代码（如 NVDA / 0700.HK）", value="")
    in_sh = st.number_input("持仓股数", min_value=0.0, value=100.0, step=10.0)
    in_cost = st.number_input("持仓均价（原币种）", min_value=0.01, value=100.0, step=1.0)
    if st.button("保存至当前账本", type="primary", width="stretch") and in_tk.strip() and in_sh > 0:
        sym = normalize_ticker(in_tk)
        updated = [h for h in st.session_state["cockpit_holdings"] if normalize_ticker(h["ticker"]) != sym]
        updated.append({"ticker": sym, "shares": float(in_sh), "avg_cost": float(in_cost)})
        st.session_state["cockpit_holdings"] = updated
        st.rerun()

    if st.session_state["cockpit_holdings"]:
        del_sym = st.selectbox("删除持仓", [h["ticker"] for h in st.session_state["cockpit_holdings"]])
        if st.button("🗑️ 移除选中标的", width="stretch"):
            st.session_state["cockpit_holdings"] = [h for h in st.session_state["cockpit_holdings"] if h["ticker"] != del_sym]
            st.rerun()

    st.markdown("---")
    st.subheader("☁️ 账本持久化与导入导出")
    if st.button("☁️ 同步持仓到 GitHub 仓库", width="stretch", disabled=not is_admin):
        ok, msg = _save_portfolio_to_github(st.session_state["cockpit_holdings"])
        (st.success if ok else st.warning)(msg)

    export_bytes = json.dumps({"holdings": st.session_state["cockpit_holdings"]}, ensure_ascii=False, indent=2).encode("utf-8")
    st.download_button("⬇️ 导出账本 JSON", data=export_bytes, file_name="paper_portfolio.json", mime="application/json", width="stretch")

    uploaded = st.file_uploader("⬆️ 导入账本 JSON", type=["json"])
    if uploaded is not None:
        try:
            imp = json.loads(uploaded.read().decode("utf-8"))
            if isinstance(imp.get("holdings"), list):
                st.session_state["cockpit_holdings"] = imp["holdings"]
                st.success("已导入账本！")
                st.rerun()
        except Exception as exc:
            st.error(f"JSON 格式错误: {exc}")

# ==================== 主体：持仓多币种估值 + 2×ATR 风控 + Alpha/Beta 归因 ====================
holdings = st.session_state["cockpit_holdings"]
if not holdings:
    st.info("当前账本为空，请在左侧边栏添加持仓。")
    st.stop()

data_svc = MarketDataService()
rows = []
alerts = []
close_hist: dict[str, pd.Series] = {}
ohlcv_hist: dict[str, pd.DataFrame] = {}
mv_usd_map: dict[str, float] = {}

with st.spinner("正在拉取最新行情、ATR 止损位与历史归因序列..."):
    for h in holdings:
        sym = normalize_ticker(h["ticker"])
        shares = float(h["shares"])
        cost = float(h["avg_cost"])
        native_ccy = "HKD" if sym.endswith(".HK") else "USD"
        to_usd = (1.0 / fx_rates["HKD"]) if native_ccy == "HKD" else 1.0

        df = data_svc.get_ohlcv(sym, period="1y")
        if df is None or len(df) < 20:
            continue

        close = df["Close"].astype(float)
        last_px = float(close.iloc[-1])
        high_20 = float(df["High"].tail(20).max())
        tr = pd.concat(
            [(df["High"] - df["Low"]), (df["High"] - close.shift(1)).abs(), (df["Low"] - close.shift(1)).abs()],
            axis=1,
        ).max(axis=1)
        atr14 = float(tr.rolling(14, min_periods=1).mean().iloc[-1])
        stop_px = round(max(0.01, high_20 - 2.0 * atr14), 2)
        dist_stop_pct = round((last_px / stop_px - 1.0) * 100.0, 2)

        mv_native = shares * last_px
        cost_native = shares * cost
        pnl_pct = round((last_px / cost - 1.0) * 100.0, 2)

        mv_usd = mv_native * to_usd
        cost_usd = cost_native * to_usd
        mv_usd_map[sym] = mv_usd
        close_hist[sym] = close
        ohlcv_hist[sym] = df

        if last_px <= stop_px:
            status = "🔴 触发止损"
            alerts.append(f"**{sym}** 现价 `{last_px:.2f}` 已跌破 2×ATR 追踪止损位 `{stop_px:.2f}`！")
        elif dist_stop_pct <= 3.0:
            status = "🟡 逼近止损"
            alerts.append(f"**{sym}** 距 2×ATR 止损位仅剩 `{dist_stop_pct:+.2f}%`，注意风控。")
        else:
            status = "🟢 安全垫上方"

        rows.append(
            {
                "代码": sym,
                "币种": native_ccy,
                "股数": shares,
                "均价": round(cost, 2),
                "现价": round(last_px, 2),
                "浮盈%": pnl_pct,
                f"市值({display_ccy})": round(mv_usd * fx_rates[display_ccy], 2),
                f"盈亏({display_ccy})": round((mv_usd - cost_usd) * fx_rates[display_ccy], 2),
                "2×ATR追踪止损": stop_px,
                "距止损%": dist_stop_pct,
                "风控状态": status,
                "_mv_usd": mv_usd,
                "_cost_usd": cost_usd,
            }
        )

if not rows:
    st.warning("未能获取到持仓标的有效行情，请稍后重试。")
    st.stop()

port_df = pd.DataFrame(rows)
tot_mv_usd = float(port_df["_mv_usd"].sum())
tot_cost_usd = float(port_df["_cost_usd"].sum())
tot_pnl_usd = tot_mv_usd - tot_cost_usd
tot_pnl_pct = round((tot_pnl_usd / max(tot_cost_usd, 1e-6)) * 100.0, 2)
port_df["仓位占比%"] = (port_df["_mv_usd"] / max(tot_mv_usd, 1e-6) * 100.0).round(1)

# 基准行情拉取（复用于 Alpha/Beta 归因 与 买方 MCTR/对冲单）
spy_df = None
hsi_df = None
try:
    spy_df = data_svc.get_ohlcv("SPY", period="1y")
except Exception:
    pass
try:
    hsi_df = data_svc.get_ohlcv("^HSI", period="1y")
except Exception:
    pass

# Alpha / Beta 归因（对标 SPY）
alpha_ann, beta_val, corr_val = None, None, None
try:
    if spy_df is not None and not spy_df.empty and close_hist:
        px_df = pd.DataFrame(close_hist).dropna()
        ret_df = px_df.pct_change().dropna()
        w_vec = pd.Series({k: mv_usd_map[k] / max(tot_mv_usd, 1e-6) for k in px_df.columns})
        p_ret = (ret_df * w_vec).sum(axis=1)
        b_ret = spy_df["Close"].pct_change().reindex(p_ret.index).dropna()
        common = p_ret.index.intersection(b_ret.index)
        if len(common) >= 40:
            pr, br = p_ret.loc[common], b_ret.loc[common]
            cov = float(np.cov(pr, br)[0, 1])
            var_b = float(np.var(br, ddof=1))
            beta_val = round(cov / var_b, 2) if var_b > 0 else 1.0
            alpha_ann = round((float(pr.mean()) - beta_val * float(br.mean())) * 252.0 * 100.0, 2)
            corr_val = round(float(pr.corr(br)), 2)
except Exception:
    pass

# 顶部 5 联 KPI
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(f"组合总市值 ({display_ccy})", f"{tot_mv_usd * fx_rates[display_ccy]:,.0f}", f"持仓 {len(port_df)} 只")
k2.metric(f"累计浮盈 ({display_ccy})", f"{tot_pnl_usd * fx_rates[display_ccy]:+,.0f}", f"{tot_pnl_pct:+.2f}%")
k3.metric("组合 Beta (vs SPY)", f"{beta_val}" if beta_val is not None else "N/A", f"相关性 {corr_val}" if corr_val is not None else "")
k4.metric("年化 Alpha (估算)", f"{alpha_ann:+.2f}%" if alpha_ann is not None else "N/A", "相对大盘超额")
k5.metric("风控告警数", f"{len(alerts)} 条", "存在触发/逼近止损" if alerts else "全部安全", delta_color="inverse")

if alerts:
    for a in alerts:
        st.error(f"🚨 {a}")
else:
    st.success("✅ 所有持仓均运行在 2×ATR 追踪止损安全垫上方。")

show_cols = [
    "代码", "币种", "股数", "均价", "现价", "浮盈%", "仓位占比%",
    f"市值({display_ccy})", f"盈亏({display_ccy})", "2×ATR追踪止损", "距止损%", "风控状态",
]
st.dataframe(port_df[show_cols], width="stretch", hide_index=True)

c_left, c_right = st.columns(2)
with c_left:
    fig_pie = px.pie(port_df, names="代码", values="仓位占比%", hole=0.45, title="多币种折算后真实仓位结构 (%)")
    st.plotly_chart(style_terminal_chart(fig_pie, height=340), width="stretch")
with c_right:
    fig_pnl = px.bar(
        port_df.sort_values("浮盈%"),
        x="浮盈%",
        y="代码",
        orientation="h",
        color="浮盈%",
        color_continuous_scale=["#FF5252", "#848E9C", "#00E676"],
        title="个股浮动盈亏率对比 (%)",
    )
    st.plotly_chart(style_terminal_chart(fig_pnl, height=340), width="stretch")

# ==================== 机构级组合尾部风险、相关性与压力测试 ====================
st.markdown("---")
st.subheader("🛡️ 机构级组合尾部风险、相关性与流动性门禁")
w_map = {k: v / max(tot_mv_usd, 1e-6) for k, v in mv_usd_map.items()}
risk_rep = evaluate_portfolio_risk(ohlcv_hist, w_map, total_mv_usd=tot_mv_usd, hkd_per_usd=fx_rates["HKD"])

if risk_rep is None:
    st.info("持仓有效历史行情不足 30 个交易日，暂无法计算 VaR 与相关性矩阵。")
else:
    rk1, rk2, rk3, rk4, rk5 = st.columns(5)
    rk1.metric("组合年化波动率", f"{risk_rep.ann_vol_pct}%", f"样本 {risk_rep.sample_days} 日")
    rk2.metric("单日 95% VaR", f"{risk_rep.var_95_1d_pct}%", f"99% VaR: {risk_rep.var_99_1d_pct}%", delta_color="inverse")
    rk3.metric("单日 95% CVaR (尾部均值)", f"{risk_rep.cvar_95_1d_pct}%", "极端日平均亏损", delta_color="inverse")
    rk4.metric("有效独立下注数", f"{risk_rep.effective_n_bets}", f"持仓 {len(w_map)} 只")
    rk5.metric("分散化比率", f"{risk_rep.diversification_ratio}", "越高分散效果越好")

    for w_msg in risk_rep.data_health_warnings + risk_rep.liquidity_warnings + risk_rep.high_corr_pairs:
        st.warning(f"⚠️ {w_msg}")

    rc_l, rc_r = st.columns([1.05, 1.15])
    with rc_l:
        if len(risk_rep.corr_matrix) >= 2:
            fig_corr = px.imshow(
                risk_rep.corr_matrix,
                text_auto=True,
                color_continuous_scale=["#2962FF", "#131722", "#FF5252"],
                zmin=-1,
                zmax=1,
                title="持仓日收益相关性热力图（≥0.75 为同源抱团预警）",
            )
            st.plotly_chart(style_terminal_chart(fig_corr, height=340), width="stretch")
        else:
            st.caption("持仓 ≥ 2 只标的时显示相关性热力图。")
    with rc_r:
        st.markdown("#### 💥 基础情景压力测试（按美港股敞口施压）")
        st.dataframe(pd.DataFrame(risk_rep.stress_scenarios), width="stretch", hide_index=True)

# ==================== 买方级欧拉风险贡献 (MCTR)、Beta 对冲单与财报静默门禁 ====================
st.markdown("---")
st.subheader("🏦 买方级风险贡献 (MCTR)、Beta 对冲单与财报门禁")
c_t1, c_t2 = st.columns(2)
tgt_us_beta = c_t1.slider("美股组合目标 Beta", 0.0, 1.5, 0.6, 0.1)
tgt_hk_beta = c_t2.slider("港股组合目标 Beta", 0.0, 1.5, 0.6, 0.1)

euler_rep = decompose_risk_and_hedges(
    ohlcv_hist,
    mv_usd_map,
    spy_df=spy_df,
    hsi_df=hsi_df,
    hkd_per_usd=fx_rates["HKD"],
    target_us_beta=tgt_us_beta,
    target_hk_beta=tgt_hk_beta,
)

if euler_rep is not None:
    st.caption(
        f"基于 {euler_rep.sample_days} 个共同交易日；风险贡献占比之和严格为 100%（欧拉分解）。`*` 表示基准重合样本不足，Beta 默认按 1.00 处理。"
    )
    eu_l, eu_r = st.columns([1.25, 1.0])
    with eu_l:
        st.markdown("#### 📐 个股边际与成分风险贡献（资本占比 vs 真实风险占比）")
        st.dataframe(euler_rep.risk_contribution_table, width="stretch", hide_index=True)
    with eu_r:
        st.markdown("#### ⚡ 个股 Beta 加权与相关性归 1 压力测试")
        st.dataframe(pd.DataFrame(euler_rep.beta_stress_scenarios), width="stretch", hide_index=True)

    for h_note in euler_rep.hedge_notes:
        st.info(f"🛡️ {h_note}")
else:
    st.info("共同历史交易日不足 25 天，暂无法执行欧拉风险贡献分解。")

# 事前财报二元事件扫雷（只查当前持仓，带 1 小时缓存）
earn_alerts: list[str] = []
for sym in mv_usd_map.keys():
    days_left, dt_str = _cached_earnings_days(sym)
    if days_left is not None and 0 <= days_left <= 7:
        earn_alerts.append(f"`{sym}` 预计于 **{dt_str}**（距今 **{days_left} 天**）披露财报，常规止损难防跳空，建议控制仓位。")

if earn_alerts:
    for ea in earn_alerts:
        st.warning(f"📅 财报静默预警：{ea}")
else:
    st.caption("📅 当前持仓近期（7 日内）未探测到即将披露的财报（部分港股免费源缺失，请交叉核对港交所披露易）。")

# 快速买方等风险定仓计算器（把“买多少股”标准化）
with st.expander("🧮 新开仓等风险定仓计算器（1R 止损 / 波动率目标 / 回撤降杠杆 / 港股一手取整）", expanded=False):
    sz1, sz2, sz3, sz4, sz5 = st.columns(5)
    sz_tk = sz1.text_input("拟开仓代码", value="0700.HK")
    sz_eq = sz2.number_input("账户总净值 (USD)", min_value=1000.0, value=round(max(float(tot_mv_usd), 50000.0), 0), step=5000.0)
    sz_px = sz3.number_input("计划入场价 (原币种)", min_value=0.01, value=400.0, step=1.0)
    sz_sl = sz4.number_input("止损价 (原币种)", min_value=0.01, value=368.0, step=1.0)
    sz_dd = sz5.number_input("当前账户回撤 (%)", min_value=-50.0, max_value=0.0, value=0.0, step=0.5)

    sz6, sz7, sz8 = st.columns(3)
    sz_vol = sz6.slider("标的历史年化波动率 (%)", 10.0, 120.0, 38.0, 2.0) / 100.0
    sz_lot = sz7.selectbox("港股每手股数", [100, 200, 400, 500, 1000], index=0)
    sz_risk = sz8.slider("单笔 1R 风险上限 (%)", 0.25, 2.5, 1.0, 0.25) / 100.0

    if st.button("计算机构级参考股数", type="primary"):
        norm_sz = normalize_ticker(sz_tk)
        ed_days, _ = _cached_earnings_days(norm_sz)
        ticket = compute_institutional_position_size(
            ticker=norm_sz,
            entry_price=sz_px,
            stop_loss_price=sz_sl,
            account_equity_usd=sz_eq,
            stock_ann_vol=sz_vol,
            hkd_per_usd=fx_rates["HKD"],
            risk_per_trade_pct=sz_risk,
            drawdown_from_hwm_pct=sz_dd,
            earnings_days=ed_days,
            hk_lot_size=sz_lot,
        )
        st.success(
            f"**{ticket.ticker}**：建议 **`{ticket.recommended_shares:,}` 股**（名义约 `${ticket.actual_notional_usd:,.0f}` / "
            f"占比 `{ticket.actual_weight_pct}%`）｜打满止损最大亏损 `${ticket.max_stop_loss_usd:,.0f}`（`{ticket.stop_loss_pct_of_equity}%` 净值）｜"
            f"核心约束：**{ticket.binding_constraint}**"
        )
        for n in ticket.notes:
            st.warning(n)

# ==================== 一键推送飞书风控快报 ====================
st.markdown("---")
st.subheader("📨 飞书持仓风控快报测试")
fc1, fc2, fc3 = st.columns([2.2, 1.5, 1])
custom_wh = fc1.text_input("可选：临时 Webhook（留空读管理员 Secrets）", value="", type="password")
custom_sec = fc2.text_input("可选：临时签名密钥（机器人开启签名时填）", value="", type="password")
if fc3.button("📨 一键推送持仓快报", type="primary", width="stretch"):
    wh_url = custom_wh.strip() or (get_secret("FEISHU_WEBHOOK_URL") if is_admin else "")
    wh_sec = custom_sec.strip() if custom_wh.strip() else (get_secret("FEISHU_WEBHOOK_SECRET") if is_admin else "")
    if not wh_url:
        st.warning("请填入临时飞书 Webhook，或在管理员模式下配置 FEISHU_WEBHOOK_URL。")
    else:
        md_lines = [
            f"**💼 持仓总览（统一折算 {display_ccy}）**",
            f"- 总市值：`{tot_mv_usd * fx_rates[display_ccy]:,.0f}` | 累计浮盈：**`{tot_pnl_pct:+.2f}%`** | Beta：`{beta_val}` / Alpha：`{alpha_ann}%`",
        ]
        if risk_rep is not None:
            md_lines.append(
                f"- 组合波动：`{risk_rep.ann_vol_pct}%` | 单日 95% VaR：`{risk_rep.var_95_1d_pct}%` | CVaR：`{risk_rep.cvar_95_1d_pct}%` | 分散化比率：`{risk_rep.diversification_ratio}`"
            )
        if euler_rep is not None and not euler_rep.risk_contribution_table.empty:
            top_rc = euler_rep.risk_contribution_table.iloc[0]
            md_lines.append(
                f"- 最大风险贡献源：**`{top_rc['代码']}`**（资本占比 `{top_rc['资本占比%']}%` → 贡献了 **`{top_rc['风险贡献占比%']}%`** 组合波动）"
            )
        md_lines.extend(["", "**🛡️ 止损、财报与流动性风控巡检**"])
        all_warns = alerts + earn_alerts + (risk_rep.liquidity_warnings + risk_rep.high_corr_pairs if risk_rep else [])
        md_lines.extend([f"- {a}" for a in all_warns] if all_warns else ["- 全部持仓处于 2×ATR 安全垫上方，无财报静默期、相关性抱团或流动性异常。"])
        try:
            res = send_feishu_card(
                title=f"持仓风控快报（浮盈 {tot_pnl_pct:+.2f}%）",
                markdown_body="\n".join(md_lines),
                template="red" if alerts else ("orange" if all_warns else "green"),
                webhook_url=wh_url,
                secret=wh_sec or None,
            )
            code = res.get("code", res.get("StatusCode", -1)) if isinstance(res, dict) else -1
            if code == 0:
                st.success("✅ 飞书推送成功，请前往飞书群查收风控卡片！")
            else:
                st.error(f"❌ 飞书拒收 (code={code})：{res.get('msg', res) if isinstance(res, dict) else res}")
        except Exception as exc:
            st.error(f"飞书推送失败：{exc}")

st.markdown("---")
render_glossary_and_disclaimer()
