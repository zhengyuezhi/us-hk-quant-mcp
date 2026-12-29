import base64
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from quant_studio.config.markets import normalize_ticker
from quant_studio.data.cache import MarketDataService
from quant_studio.notify.feishu import send_feishu_card
from quant_studio.ui.theme import inject_terminal_theme, render_page_header, style_terminal_chart

st.set_page_config(page_title="Portfolio Cockpit · 持仓与风控中心", page_icon="💼", layout="wide")
inject_terminal_theme()

PORTFOLIO_LOCAL = Path("data/paper_portfolio.json")
GITHUB_PORTFOLIO_PATH = "data/paper_portfolio.json"


def _get_secret(key: str, default: str = "") -> str:
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        return str(st.secrets.get(key, default)).strip()
    except Exception:
        return default


@st.cache_data(ttl=1800)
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


def _load_portfolio_initial() -> list[dict]:
    token, repo, branch = _get_secret("GITHUB_TOKEN"), _get_secret("GITHUB_REPO"), _get_secret("GITHUB_BRANCH", "main")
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

    token, repo, branch = _get_secret("GITHUB_TOKEN"), _get_secret("GITHUB_REPO"), _get_secret("GITHUB_BRANCH", "main")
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
    title="Portfolio Cockpit · 多币种持仓与风控中心",
    subtitle="USD/HKD/CNY 实时汇率折算 · 2×ATR 动态止损预警 · Alpha/Beta 归因 · GitHub 云端同步与飞书推送",
    badge_text=f"汇率 USD/HKD {fx_rates['HKD']} · USD/CNY {fx_rates['CNY']}",
    badge_level="green",
)

# ==================== 侧边栏：账本管理 + 访客/管理员权限控制 ====================
with st.sidebar:
    st.subheader("💱 估值与权限设置")
    display_ccy = st.selectbox("统一折算币种", ["USD", "HKD", "CNY"], index=0)

    admin_pwd_cfg = _get_secret("ADMIN_PASSWORD")
    is_admin = True
    if admin_pwd_cfg:
        pwd_in = st.text_input("管理员口令（仅云端同步/推送需验证）", type="password")
        is_admin = (pwd_in == admin_pwd_cfg)
        if not is_admin:
            st.caption("当前为访客模拟模式：可自由增删试算或导入/导出 JSON，不影响站长云端账本。")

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

# Alpha / Beta 归因（对标 SPY）
alpha_ann, beta_val, corr_val = None, None, None
try:
    spy_df = data_svc.get_ohlcv("SPY", period="1y")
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

show_cols = ["代码", "币种", "股数", "均价", "现价", "浮盈%", "仓位占比%", f"市值({display_ccy})", f"盈亏({display_ccy})", "2×ATR追踪止损", "距止损%", "风控状态"]
st.dataframe(port_df[show_cols], width="stretch", hide_index=True)

c_left, c_right = st.columns(2)
with c_left:
    fig_pie = px.pie(port_df, names="代码", values="仓位占比%", hole=0.45, title="多币种折算后真实仓位结构 (%)")
    st.plotly_chart(style_terminal_chart(fig_pie, height=340), width="stretch")
with c_right:
    fig_pnl = px.bar(
        port_df.sort_values("浮盈%"),
