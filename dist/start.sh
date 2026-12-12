#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

runtimes=$(docker info --format '{{json .Runtimes}}')
files=(-f docker-compose.yml)
if [[ $runtimes == *'"nvidia"'* ]]; then
  echo 'Dùng NVIDIA Container Toolkit.'
  files+=(-f docker-compose.toolkit.yml)
else
  echo 'Docker chưa có runtime NVIDIA. Kiểm tra thiết bị và thư viện GPU trên máy.'
  for path in /dev/nvidia{0,ctl,-uvm,-uvm-tools} /lib/x86_64-linux-gnu/{libcuda,libnvidia-ml,libnvidia-ptxjitcompiler}.so.1; do
    if [[ ! -e $path ]]; then
      echo "Thiếu $path. Kiểm tra driver hoặc cài NVIDIA Container Toolkit cho Docker." >&2
      exit 1
    fi
  done
fi

docker compose "${files[@]}" up -d --wait --wait-timeout 420
echo 'AI4LIFE đang chạy tại http://localhost:9012'
