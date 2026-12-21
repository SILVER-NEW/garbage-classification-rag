#!/usr/bin/env bash
# 一键启动：检查 Ollama 服务 -> 启动 FastAPI 后端 -> 打开浏览器
set -e
cd "$(dirname "$0")"

echo "[1/3] 检查 Ollama 服务..."
if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "  Ollama 未运行，请先启动：ollama serve"
  exit 1
fi
echo "  Ollama 正常（模型：${OLLAMA_VISION_MODEL:-qwen3-vl:4b}）"

echo "[2/3] 检查 Python 依赖..."
python3 -c "import fastapi,uvicorn,PIL" 2>/dev/null || {
  echo "  缺少依赖，请执行：pip install -r requirements.txt"
  exit 1
}

echo "[3/3] 启动服务，浏览器访问 http://localhost:8000"
python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000
