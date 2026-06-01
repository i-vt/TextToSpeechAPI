#!/usr/bin/env bash
set -euo pipefail

if ! docker info 2>/dev/null | grep -q "Runtimes.*nvidia"; then
  echo "⚠️  NVIDIA Docker runtime not found."
  echo "   Run: sudo apt install nvidia-container-toolkit && sudo systemctl restart docker"
  exit 1
fi

# Kill any old containers that might conflict
docker rm -f voicelab voicelab-api voicelab-ui 2>/dev/null || true

echo "🔨  Building image…"
docker compose build

echo "🚀  Starting container…"
docker compose up -d

echo ""
echo "⏳  Waiting for service to be healthy (first run downloads models ~2GB)…"
for i in $(seq 1 40); do
  if curl -sf http://localhost:42215/api/health > /dev/null 2>&1; then
    echo "  ✅ Service is up!"
    break
  fi
  sleep 5
  printf "  … %d/40\r" "$i"
done

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║   VoiceLab TTS Studio is running!               ║"
echo "╠══════════════════════════════════════════════════╣"
echo "║  Web UI   →  http://localhost:42215             ║"
echo "║  API      →  http://localhost:42215/api/        ║"
echo "║  API docs →  http://localhost:42215/api/docs    ║"
echo "╚══════════════════════════════════════════════════╝"
