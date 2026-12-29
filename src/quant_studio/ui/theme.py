import plotly.graph_objects as go
import streamlit as st

TERMINAL_CSS = """
<style>
    /* 1. 压缩顶部冗余留白，提升信息密度 */
    .block-container {
        padding-top: 1.6rem !important;
        padding-bottom: 2rem !important;
        max-width: 96% !important;
    }

    /* 2. 全局等宽数字（价格/涨跌幅垂直对齐） */
    [data-testid="stMetricValue"], [data-testid="stMetricDelta"], .stDataFrame {
        font-variant-numeric: tabular-nums !important;
    }

    /* 3. 将原生 st.metric 改造为机构终端 KPI 卡片 */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #131722 0%, #171C28 100%);
        border: 1px solid #232938;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        transition: border-color 0.2s ease, transform 0.15s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: #2962FF;
        transform: translateY(-1px);
    }
    div[data-testid="stMetric"] label {
        color: #848E9C !important;
        font-size: 0.80rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.3px;
    }
    div[data-testid="stMetricValue"] {
        color: #F0F3FA !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
    }

    /* 4. 侧边栏深色边框与导航美化 */
    section[data-testid="stSidebar"] {
        background-color: #0E121A !important;
        border-right: 1px solid #1E2433 !important;
    }

    /* 5. 标签页改为现代下划线极简风 */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #1E2433;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border-radius: 6px 6px 0 0;
        padding: 8px 16px;
        color: #848E9C;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        color: #FFFFFF !important;
        border-bottom: 2px solid #2962FF !important;
        background-color: rgba(41, 98, 255, 0.08) !important;
    }

    /* 6. 主按钮霓虹微光质感 */
    button[kind="primary"] {
        background: linear-gradient(90deg, #2962FF 0%, #1E53E5 100%) !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 10px rgba(41, 98, 255, 0.35);
    }

    /* 7. 自定义状态徽章与区块标题 */
    .qs-header-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 14px 20px;
        margin-bottom: 18px;
        background: linear-gradient(90deg, #131722 0%, #1A2236 100%);
        border: 1px solid #232938;
        border-left: 4px solid #2962FF;
        border-radius: 10px;
    }
    .qs-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0;
    }
    .qs-subtitle {
        font-size: 0.85rem;
        color: #848E9C;
        margin-top: 4px;
    }
    .qs-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.4px;
    }
    .qs-badge-green { background: rgba(0, 200, 83, 0.15); color: #00E676; border: 1px solid rgba(0, 200, 83, 0.35); }
    .qs-badge-amber { background: rgba(255, 171, 0, 0.15); color: #FFD740; border: 1px solid rgba(255, 171, 0, 0.35); }
    .qs-badge-red   { background: rgba(255, 23, 68, 0.15); color: #FF5252; border: 1px solid rgba(255, 23, 68, 0.35); }

    .qs-nav-card {
        background: #131722;
        border: 1px solid #232938;
        border-radius: 10px;
        padding: 14px 16px;
        height: 100%;
    }
    .qs-nav-card h4 {
        margin: 0 0 6px 0;
        font-size: 0.95rem;
        color: #F0F3FA;
    }
    .qs-nav-card p {
        margin: 0;
        font-size: 0.82rem;
        color: #848E9C;
        line-height: 1.45;
    }

    /* 隐藏底部 Made with Streamlit */
    footer { visibility: hidden; }
</style>
"""


def inject_terminal_theme() -> None:
    """在每个页面开头调用，注入机构级暗黑金融终端样式。"""
    st.markdown(TERMINAL_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str, badge_text: str = "", badge_level: str = "green") -> None:
    """渲染统一的终端顶部标题栏。"""
    badge_html = ""
    if badge_text:
        cls = f"qs-badge qs-badge-{badge_level}"
        badge_html = f'<span class="{cls}">{badge_text}</span>'
    st.markdown(
        f"""
        <div class="qs-header-bar">
            <div>
                <div class="qs-title">{title}</div>
                <div class="qs-subtitle">{subtitle}</div>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_terminal_chart(fig: go.Figure, height: int = 420) -> go.Figure:
    """统一所有 Plotly 图表为 TradingView 暗黑金融风格。"""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#131722",
        height=height,
        margin=dict(l=12, r=12, t=42, b=12),
        font=dict(color="#D1D4DC", size=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="#1E2433", zerolinecolor="#2A3142"),
        yaxis=dict(gridcolor="#1E2433", zerolinecolor="#2A3142"),
    )
    return fig
