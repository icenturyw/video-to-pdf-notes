#!/usr/bin/env bash
set -euo pipefail

cd /root/wdkns-skills-web

export APP_SECRET_KEY="${APP_SECRET_KEY:-replace-this-in-production}"
export APP_DEBUG="${APP_DEBUG:-false}"
export APP_START_WORKER=false
export APP_MAX_UPLOAD_BYTES="${APP_MAX_UPLOAD_BYTES:-1073741824}"
export GROQ_API_KEY="${GROQ_API_KEY:-}"
export GROQ_TRANSCRIBE_MODEL="${GROQ_TRANSCRIBE_MODEL:-whisper-large-v3-turbo}"

PYTHON="${PYTHON:-python3}"
exec "$PYTHON" worker.py
