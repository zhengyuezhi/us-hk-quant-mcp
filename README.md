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
- `QUANT_ADMIN_PASSWORD`：Streamlit 页面访问口令
- `QUANT_CACHE_DIR`：本地行情缓存目录

## 核心能力与云端部署

- **33 个 MCP 工具**：覆盖实时/准实时快照、技术风控体检、多源融合诊断（v2）、数据质量 A/B/C 闸门、事件日历、资金流向、账户感知整手订单票据、主题链压力测试与决策台账（v3.1）。
- **Hugging Face Spaces / Render 部署**：见 [docs/HF_SPACES_DEPLOY.md](docs/HF_SPACES_DEPLOY.md)。

> ⚠️ 本项目所有模型、评分与风控位仅用于量化研究与模拟参考，不构成投资建议。
