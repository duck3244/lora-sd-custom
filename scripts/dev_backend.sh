#!/usr/bin/env bash
# LoRA SD Custom — API 서버 (torch 미import, 워커 subprocess 격리)
set -e
PY=~/miniconda3/envs/py311_pt/bin/python
cd "$(dirname "$0")/.."
exec "$PY" -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000 --reload
