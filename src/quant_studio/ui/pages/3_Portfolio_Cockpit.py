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
        with urllib.request.urlopen(req
