#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
docker compose version
docker info >/dev/null
mode=${1:-auto}
if [[ $mode == auto ]]; then
  if docker info --format '{{json .Runtimes}}' | grep -q '"nvidia"' && nvidia-smi >/dev/null 2>&1; then
    mode=gpu
  elif [[ -e /dev/nvidia0 && -e /dev/nvidia-uvm-tools && -e /lib/x86_64-linux-gnu/libcuda.so.1 && -e /lib/x86_64-linux-gnu/libnvidia-ml.so.1 && -e /lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1 ]]; then
    mode=direct
  else
    mode=cpu
  fi
fi
files=(-f compose.yaml -f compose.override.yaml)
case "$mode" in
  gpu|direct) files+=(-f "compose.$mode.yaml") ;;
  cpu) ;;
  *) echo 'bash start.sh [auto|cpu|gpu|direct]'; exit 2 ;;
esac
if [[ ! -e .env ]]; then
  umask 077
  password=$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')
  cat >.env <<ENV
NEO4J_PASSWORD=$password
API_PORT=18000
CHAT_UI_PORT=9012
EMBED_PORT=18080
LLM_PORT=18081
EMBEDDING_URL=http://embedding:8080/v1/embeddings
LLM_BASE_URL=http://llm:8080/v1
LLM_MODEL=Qwen3-4B
LLM_DISABLE_THINKING=true
ENV
fi
compose=(docker compose "${files[@]}")
for image in $("${compose[@]}" config --images | sort -u); do
  if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker load -i images.tar
    break
  fi
done
echo "AI4LIFE ($mode)"
"${compose[@]}" up -d --no-build --pull never --wait --wait-timeout 420
"${compose[@]}" port chat-ui 9012
