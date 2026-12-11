#!/usr/bin/env bash
# Lần đầu (volume /data chưa có database neo4j): nạp dump dựng sẵn. Mật khẩu vẫn lấy từ NEO4J_AUTH.
set -e
if [ ! -d /data/databases/neo4j ]; then
  mkdir -p /data/databases /data/transactions
  chown -R neo4j:neo4j /data
  su-exec neo4j:neo4j neo4j-admin database load neo4j --from-path=/seed --overwrite-destination=true
fi
exec /startup/docker-entrypoint.sh "$@"
