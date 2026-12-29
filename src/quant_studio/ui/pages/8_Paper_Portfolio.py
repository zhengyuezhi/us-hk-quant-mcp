import pandas as pd
import plotly.express as px
import streamlit as st

from quant_studio.analytics.risk import PortfolioRiskAnalyzer
from quant_studio.portfolio.tracker import PaperPortfolioLedger

st.set_page_config(page_title="持仓监控与模拟盘账本", page_icon="💼", layout="wide")
st.title("💼 实盘 / 模拟盘持仓监控与风控账本")
st.caption("实时浮盈追踪 · 2×ATR 动态止损预警 · 持仓相关性体检 · JSON 一键备份恢复")

ledger = PaperPortfolioLedger()

# 侧边栏：账本管理 + JSON 持久化备份/恢复
with st.sidebar:
    st.header("账本操作")
    new_cash = st.number_input("可用现金", min_value=0.0, value=float(ledger.cash), step=5000.0)
    if st.button("更新现金余额"):
        ledger.cash = float(new_cash)
        ledger.save()
        st.rerun()

    st.markdown("---")
    st.subheader("新增 / 更新持仓")
    in_ticker = st.text_input("代码（如 NVDA / 0700）", value="")
    in_shares = st.number_input("持仓股数", min_value=0.0, value=100.0, step=10.0)
    in_cost = st.number_input("持仓均价", min_value=0.0, value=100.0, step=1.0)
    in_note = st.text_input("买入逻辑备注", value="")
    if st.button("💾 保存持仓", type="primary") and in_ticker.strip():
        ledger.upsert_holding(in_ticker, in_shares, in_cost, in_note)
        st.rerun()

    if ledger.holdings:
        del_sym = st.selectbox("平仓移除标的", [h.ticker for h in ledger.holdings])
        if st.button("🗑️ 移除选中标的"):
            ledger.remove_holding(del_sym)
            st.rerun()

    st.markdown("---")
    st.subheader("云端防丢失：备份与恢复")
    st.download_button(
        "⬇️ 导出账本备份 (JSON)",
        data=ledger.export_json().encode("utf-8"),
        file_name="paper_portfolio_backup.json",
        mime="application/json",
    )
    uploaded = st.file_uploader("上传 JSON 恢复账本", type=["json"])
    if uploaded is not None:
        try:
            ledger.import_json(uploaded.read().decode("utf-8"))
            st.success("账本已恢复！")
            st.rerun()
        except Exception as exc:
            st.error(f"恢复失败：{exc}")

# 主面板：实时估值与风控扫描
with st.spinner("正在拉取最新行情并计算 2×ATR 动态止损线..."):
    snap = ledger.evaluate()

k1, k2, k3, k4 = st.columns(4)
k1.metric("账户总资产（名义）", f"{snap.total_equity:,.2f}")
k2.metric("持仓总市值", f"{snap.total_market_value:,.2f}")
k3.metric("可用现金", f"{snap.cash:,.2f}")
k4.metric("持仓总浮盈", f"{snap.total_unrealized_pnl:+,.2f}", f"{snap.total_unrealized_pnl_pct:+.2f}%")

for msg in snap.alerts:
    st.warning(msg)

if snap.holdings:
    df = pd.DataFrame(
        [
            {
                "代码": h.ticker,
                "币种": h.currency,
                "股数": h.shares,
                "成本价": h.avg_cost,
                "现价": h.last_price,
                "市值": h.market_value,
                "仓位%": h.weight_pct,
                "浮盈": h.unrealized_pnl,
                "浮盈%": h.unrealized_pnl_pct,
                "2×ATR止损位": h.stop_loss_2atr,
                "距止损%": h.dist_to_stop_pct,
                "风控状态": h.alert,
                "备注": h.note,
            }
            for h in snap.holdings
        ]
    )
    st.dataframe(df, width="stretch", hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        pie_df = pd.DataFrame(
            [{"项目": h.ticker, "金额": h.market_value} for h in snap.holdings]
            + ([{"项目": "现金", "金额": snap.cash}] if snap.cash > 0 else [])
        )
        fig_pie = px.pie(pie_df, names="项目", values="金额", title="当前资产配置占比", hole=0.4)
        st.plotly_chart(fig_pie, width="stretch")

    with c_right:
        if len(snap.holdings) >= 2:
            if st.button("🛡️ 计算当前持仓相关性与建议配权"):
                try:
                    t_list = [h.ticker for h in snap.holdings]
                    risk_res = PortfolioRiskAnalyzer().analyze_portfolio(t_list, period="1y")
                    fig_corr = px.imshow(
                        risk_res["correlation_matrix"],
                        text_auto=True,
                        color_continuous_scale="RdBu_r",
                        zmin=-1,
                        zmax=1,
                        title="当前持仓相关性矩阵（防同涨同跌）",
                    )
                    st.plotly_chart(fig_corr, width="stretch")
                    st.caption(f"波动率倒数建议权重：{risk_res['inverse_vol_weights_pct']}")
                except Exception as exc:
                    st.warning(f"相关性计算跳过：{exc}")
else:
    st.info("当前暂无持仓，请在左侧边栏添加标的。")
