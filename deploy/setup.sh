#!/usr/bin/env bash
# Chuẩn bị máy Ubuntu x86_64 có GPU NVIDIA để chạy compose.yaml.
# Chạy:  sudo bash setup.sh
# Giữ tự động cập nhật của Ubuntu:  sudo KEEP_AUTO_UPDATES=1 bash setup.sh
set -euo pipefail

die() { echo "LỖI: $*" >&2; exit 1; }
step() { echo; echo "== $*"; }
apt_get() { DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 "$@"; }

[ "$(id -u)" = 0 ] || die "cần quyền root: sudo bash setup.sh"
[ "$(uname -m)" = x86_64 ] || die "chỉ hỗ trợ x86_64"
command -v apt-get >/dev/null || die "chỉ hỗ trợ Ubuntu/Debian"

step "Kiểm tra GPU và driver"
command -v nvidia-smi >/dev/null || die "chưa có driver NVIDIA (cần >= 575)"
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1)
vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1)
echo "driver $driver, VRAM ${vram} MiB, đang dùng ${used} MiB"
[ "${driver%%.*}" -ge 575 ] || die "driver $driver quá cũ, cần >= 575"
[ "$vram" -ge 23000 ] || die "cần GPU từ 24 GB"
[ "$used" -lt 2000 ] || echo "CẢNH BÁO: GPU đang bị chiếm, model có thể không đủ bộ nhớ."

if [ "${KEEP_AUTO_UPDATES:-0}" != 1 ]; then
  step "Tắt tự động cập nhật (tránh driver bị nâng giữa chừng)"
  for unit in unattended-upgrades.service apt-daily.timer apt-daily-upgrade.timer; do
    systemctl disable --now "$unit" 2>/dev/null || true
  done
fi

step "Docker và Compose"
if ! command -v docker >/dev/null; then
  apt_get update
  apt_get install -y ca-certificates curl
  curl -fsSL https://get.docker.com | sh
fi
if ! docker compose version >/dev/null 2>&1; then
  apt_get update
  apt_get install -y docker-compose-plugin
fi

step "NVIDIA Container Toolkit"
if ! command -v nvidia-ctk >/dev/null; then
  apt_get update
  if ! apt-cache show nvidia-container-toolkit >/dev/null 2>&1; then
    apt_get install -y ca-certificates curl gnupg
    keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor --yes -o "$keyring"
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed "s#deb https://#deb [signed-by=$keyring] https://#g" \
      > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt_get update
  fi
  apt_get install -y nvidia-container-toolkit
fi
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

step "Thử GPU trong container"
docker run --rm --gpus all ubuntu:22.04 nvidia-smi -L

free=$(df -BG --output=avail /var/lib/docker | tail -n1 | tr -dc '0-9')
[ "$free" -ge 60 ] || echo "CẢNH BÁO: đĩa chỉ còn ${free} GB, nên có từ 60 GB."

step "Xong. Chạy: docker compose up -d"
