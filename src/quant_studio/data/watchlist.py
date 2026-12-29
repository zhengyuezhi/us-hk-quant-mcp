import base64
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

from quant_studio.config.markets import normalize_ticker

WATCHLIST_PATH = Path("data/hk_watchlist.txt")
GITHUB_FILE_PATH = "data/hk_watchlist.txt"
DEFAULT_HK_WATCHLIST = ["06166.HK", "09868.HK", "02015.HK", "01810.HK"]


def _get_github_config() -> tuple[str, str, str]:
    """优先从 Streamlit Secrets 读取，其次从环境变量读取 GitHub 写入配置。"""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    repo = os.environ.get("GITHUB_REPO", "").strip()      # 格式: 用户名/us-hk-quant-mcp
    branch = os.environ.get("GITHUB_BRANCH", "main").strip() or "main"

    if not token or not repo:
        try:
            import streamlit as st
            token = token or str(st.secrets.get("GITHUB_TOKEN", "")).strip()
            repo = repo or str(st.secrets.get("GITHUB_REPO", "")).strip()
            branch = str(st.secrets.get("GITHUB_BRANCH", branch)).strip() or "main"
        except Exception:
            pass

    return token, repo, branch


def _parse_lines(text: str) -> list[str]:
    items: list[str] = []
    for line in text.splitlines():
        code = line.split("#", 1)[0].strip()
        if not code:
            continue
        sym = normalize_ticker(code)
        if sym.endswith(".HK") and sym not in items:
            items.append(sym)
    return items


def load_hk_watchlist() -> list[str]:
    """读取港股自选列表（优先读 GitHub 最新版，其次读本地文件，最后回退默认列表）。"""
    token, repo, branch = _get_github_config()
    if token and repo:
        url = f"https://api.github.com/repos/{repo}/contents/{GITHUB_FILE_PATH}?ref={branch}"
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
            raw = base64.b64decode(data["content"]).decode("utf-8")
            parsed = _parse_lines(raw)
            if parsed:
                return parsed
        except Exception:
            pass

    if WATCHLIST_PATH.exists():
        parsed = _parse_lines(WATCHLIST_PATH.read_text(encoding="utf-8"))
        if parsed:
            return parsed

    return list(DEFAULT_HK_WATCHLIST)


def save_hk_watchlist(tickers: list[str]) -> tuple[bool, str]:
    """保存自选列表到本地，并同步提交回 GitHub 仓库供盘后 Actions 抓取。"""
    cleaned: list[str] = []
    for t in tickers:
        sym = normalize_ticker(t)
        if sym.endswith(".HK") and sym not in cleaned:
            cleaned.append(sym)

    content_text = "\n".join(cleaned) + ("\n" if cleaned else "")
    WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    WATCHLIST_PATH.write_text(content_text, encoding="utf-8")

    token, repo, branch = _get_github_config()
    if not token or not repo:
        return False, "已临时保存到当前页面（未配置 GITHUB_TOKEN，容器重启后将重置）"

    url = f"https://api.github.com/repos/{repo}/contents/{GITHUB_FILE_PATH}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json",
        "User-Agent": "QuantStudioPro/1.0",
    }

    # 查询文件当前 sha（若文件尚不存在则为新建）
    sha = None
    try:
        get_req = urllib.request.Request(f"{url}?ref={branch}", headers=headers)
        with urllib.request.urlopen(get_req, timeout=8) as resp:
            sha = json.loads(resp.read().decode("utf-8")).get("sha")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            return False, f"读取 GitHub 文件失败 (HTTP {exc.code})"
    except Exception as exc:
        return False, f"连接 GitHub 失败: {exc}"

    payload = {
        "message": "chore(watchlist): update HK watchlist from Streamlit UI",
        "content": base64.b64encode(content_text.encode("utf-8")).decode("ascii"),
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha

    try:
        put_req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="PUT",
        )
        with urllib.request.urlopen(put_req, timeout=10):
            return True, "已同步提交到 GitHub `data/hk_watchlist.txt`，盘后 18:30 自动抓取生效"
    except urllib.error.HTTPError as exc:
        return False, f"写入 GitHub 失败 (HTTP {exc.code})，请检查 Token 的 Contents 写权限"
    except Exception as exc:
        return False, f"写入 GitHub 异常: {exc}"


def add_hk_watchlist(ticker: str) -> tuple[bool, str]:
    sym = normalize_ticker(ticker)
    if not sym.endswith(".HK"):
        return False, f"`{ticker}` 不是港股代码（请输入如 0700、06166 或 09988.HK）"
    current = load_hk_watchlist()
    if sym in current:
        return True, f"`{sym}` 已在港股自选池中"
    current.append(sym)
    return save_hk_watchlist(current)


def remove_hk_watchlist(ticker: str) -> tuple[bool, str]:
    sym = normalize_ticker(ticker)
    current = [x for x in load_hk_watchlist() if x != sym]
    return save_hk_watchlist(current)
