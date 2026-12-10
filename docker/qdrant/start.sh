#!/usr/bin/env bash
# Lần đầu (storage chưa có collection): nạp snapshot dựng sẵn. Các lần sau: chạy bình thường.
set -e
cd /qdrant
if [ -d storage/collections/document_chunks ]; then
  exec ./entrypoint.sh
fi
exec ./entrypoint.sh --snapshot /seed/document_chunks.snapshot:document_chunks
