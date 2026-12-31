# Hugging Face Spaces（免费 2 vCPU / 16 GB RAM）一键双活部署指南

本仓库已内置双模式容器入口 `python -m quant_studio.entrypoint`，同一份 `Dockerfile` 同时兼容：
- **Render Free（默认）**：`APP_MODE=mcp`、`PORT=8000`（无需改任何 Render 配置）
- **Hugging Face Spaces（16 GB RAM 主力）**：通过环境变量即可切换运行 **Streamlit UI** 或 **MCP 后端**

---

## 方案 A：在 Hugging Face Spaces 部署 16 GB 内存版 Streamlit UI（推荐）

1. 登录 [Hugging Face Spaces](https://huggingface.co/spaces) → 点击 **Create new Space**。
2. 填写：
   - **Space name**：如 `us-hk-quant-studio`
   - **SDK**：选择 **Docker** → 模板选 **Blank**
   - **Hardware**：选 **CPU basic · 2 vCPU · 16 GB · Free**
3. 在 Space 的 **Settings → Variables and secrets** 中添加环境变量：
   - `APP_MODE` = `ui`
   - `PORT` = `7860`
   - `QUANT_ADMIN_PASSWORD` = 你的页面访问口令（放在 **Secrets** 里）
4. 在 Space 的 **Files** 中将本仓库代码同步过去（或直接在 Space 根目录创建极简 `Dockerfile`）：
   ```dockerfile
   FROM python:3.11-slim
   RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
   WORKDIR /app
   RUN git clone --depth 1 https://github.com/zhengyuezhi/us-hk-quant-mcp.git .
   RUN pip install --no-cache-dir -e .
   ENV APP_MODE=ui PORT=7860 QUANT_CACHE_DIR=/tmp/quant_cache QS_DISK_CACHE_DIR=/tmp/qs_ohlcv_cache
   EXPOSE 7860
   CMD ["python", "-m", "quant_studio.entrypoint"]
   ```
   > 只要使用上面这份 8 行 `Dockerfile`，Space 构建时会自动从 GitHub 拉取最新代码，以后在 Space 页面点一次 **Factory Reboot** 即可同步最新更新。

---

## 方案 B：在 Hugging Face Spaces 部署 16 GB 内存版 MCP 后端（Render 热备）

同上新建一个 Docker Space（如 `us-hk-quant-mcp`），仅需将环境变量改为：
- `APP_MODE` = `mcp`
- `PORT` = `7860`
- `MCP_API_KEY` = 你的 MCP 访问密钥（可选，放在 **Secrets**）

部署完成后：
- 健康检查地址：`https://<你的用户名>-us-hk-quant-mcp.hf.space/health`
- MCP 接入地址：`https://<你的用户名>-us-hk-quant-mcp.hf.space/mcp`
