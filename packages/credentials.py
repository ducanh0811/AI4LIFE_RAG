"""Credential presence only. Never print or return credential values."""

import json
import os
from pathlib import Path

from dotenv import dotenv_values

_KEYS = ("EMBEDDING_API_KEY", "LLM_API_KEY", "QDRANT_API_KEY", "NEO4J_PASSWORD")


def credential_presence(env_file: str | Path = ".env") -> dict[str, bool]:
    # Disable interpolation: no expansion of other values or ambient secrets.
    values = dotenv_values(env_file, interpolate=False)
    return {name: bool((os.environ.get(name, values.get(name)) or "").strip()) for name in _KEYS}


if __name__ == "__main__":
    print(json.dumps(credential_presence(), indent=2))
