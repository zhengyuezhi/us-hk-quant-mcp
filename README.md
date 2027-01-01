# US-HK Quant Studio Pro (`us-hk-quant-mcp`)

美股与港股量化投研、多源融合风控与 MCP 工具后端（内置 Streamlit 可视化终端与 FastMCP HTTP 服务）。

## 快速开始

### 1. 本地安装（Python ≥ 3.11）

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e .
```

### 2. 启动 MCP 服务

默认本地启动仅监听 `127.0.0.1:8000`（云端容器如 Render / Hugging Face Spaces 会自动监听 `0.0.0.0`）：

```bash
# 可选：设置鉴权密钥（非 localhost 暴露时强烈建议必填）
export MCP_API_KEY="your-secret-key"
export HOST="127.0.0.1"
export PORT="8000"

python -m quant_studio.entrypoint
```

- 健康检查：`GET http://127.0.0.1:8000/health`
- MCP 接入地址：`http://127.0.0.1:8000/mcp`（若设置了 `MCP_API_KEY`，请求头携带 `Authorization: Bearer <key>` 或 `X-API-Key: <key>`）

### 3. 启动 Streamlit 投研界面

```bash
export APP_MODE=ui
export PORT=7860
export QUANT_ADMIN_PASSWORD="your-password"
python -m quant_studio.entrypoint
```

## 常用环境变量

参考 `.env.example`：
- `APP_MODE`：`mcp`（默认）或 `ui`
- `HOST` / `PORT`：服务监听地址与端口（本地默认 `127.0.0.1:8000`）
- `MCP_API_KEY`：MCP HTTP 鉴权密钥
- `QUANT_ADMIN_PASSWORD` / `ADMIN_PASSWORD`：Streamlit 页面访问口令
- `ENABLE_FEISHU_2FA` + `FEISHU_WEBHOOK_URL`：可选开启**飞书 6 位动态授权码二次验证（2FA）**与 09:00/20:30 盘前交易台自动推送
- `FUTU_HOST` / `FUTU_PORT`：本地官方 **FutuOpenD 桌面端扫码登录**后，运行 `python -m quant_studio.portfolio.futu_readonly_sync` 自动同步只读持仓/现金/净值（严禁解锁交易密码）
- `QUANT_CACHE_DIR`：本地行情缓存目录

## 核心能力与云端部署

- **38 个 MCP 工具（v4.0 专业交易台版）**：
  - 核心 + v2 + v3.1（33 个）：实时/准实时快照、技术风控体检、多源融合诊断、数据质量 A/B/C 闸门、事件日历、资金流向、账户感知整手订单票据、主题链压力测试与决策台账。
  - v4.0 新增（5 个）：`get_position_lifecycle`（6 状态持仓机）、`evaluate_position_actions`（每日动作清单 + 同链 RS 换强去弱）、`get_risk_budget`（资金曲线三档回撤治理）、`get_chain_lead_lag_signals`（美港股产业链领先-滞后传导图谱）、`get_pit_alpha_snapshot`（自建 PIT 预期/期权/港股供给历史快照）。
- **每日 PIT 数据资产管线**：`.github/workflows/v4_pit_daily_sync.yml` 每个交易日收盘后自动追加只读 PIT 快照至 `data/pit_snapshots/`（永不覆盖历史）。
- **Hugging Face Spaces / Render 部署**：见 [docs/HF_SPACES_DEPLOY.md](docs/HF_SPACES_DEPLOY.md)。

> ⚠️ 本项目所有模型、评分与风控位仅用于量化研究与模拟参考，不构成投资建议。
