#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage: bash run.sh [--no-build] [--recreate]

Build the shared app image and start the system in the background.
Loads .env, then .env.runtime if present. Existing containers are preserved.

  --no-build   Use the existing app image without building it.
  --recreate   Allow Compose to recreate containers to apply code/config changes.
               This can interrupt an ingestion job running in the worker.
  -h, --help   Show this help.
EOF
}

build=true
recreate=false
for arg in "$@"; do
  case "$arg" in
    --no-build) build=false ;;
    --recreate) recreate=true ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$arg" >&2; usage >&2; exit 2 ;;
  esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if ! command -v docker >/dev/null 2>&1; then
  echo 'Docker is required. Install Docker and start its engine first.' >&2
  exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
  echo 'Docker Compose v2 is required (docker compose).' >&2
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  echo 'Docker engine is unavailable. Start Docker Desktop or the Docker service.' >&2
  exit 1
fi
if [[ ! -f .env ]]; then
  echo 'Missing .env. Copy .env.example to .env and configure the providers and Neo4j password.' >&2
  exit 1
fi

compose=(docker compose --env-file .env)
if [[ -f .env.runtime ]]; then
  compose+=(--env-file .env.runtime)
fi
compose+=(-f compose.yaml)

# Validate without printing configuration values or credentials.
"${compose[@]}" config --quiet
mkdir -p data
if [[ "$build" == true ]]; then
  # API and worker share one image: build once to avoid competing image exports.
  "${compose[@]}" build api
fi

up=(up -d --no-build --wait --wait-timeout 600)
if [[ "$recreate" == false ]]; then
  up+=(--no-recreate)
fi
"${compose[@]}" "${up[@]}"
"${compose[@]}" ps
echo 'System started. Default URL: http://localhost:8000 (see published API port above).'
echo 'Existing containers are preserved unless --recreate is supplied.'
