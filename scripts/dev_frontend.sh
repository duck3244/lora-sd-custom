#!/usr/bin/env bash
# LoRA SD Custom — React 프론트엔드 (Vite dev 서버, :5173)
# /api 는 vite.config.ts 프록시로 백엔드(127.0.0.1:8000)에 전달된다.
# 백엔드는 먼저 scripts/dev_backend.sh 로 띄워두면 된다.
set -e
cd "$(dirname "$0")/../frontend"
if [ ! -d node_modules ]; then
  echo "[dev_frontend] installing deps…"
  npm install
fi
exec npm run dev
