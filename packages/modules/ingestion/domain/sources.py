"""Local document references independent of HTTP and storage adapters."""

from pathlib import Path
from urllib.parse import unquote, urlsplit


def parse_local_uri(source_uri: str) -> Path:
    """local://normalized/doc.json identifies DATA_DIR/normalized/doc.json."""
    parsed = urlsplit(source_uri)
    if parsed.scheme != "local" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError("source_uri must be a local://folder/file.json URI")
    if parsed.query or parsed.fragment:
        raise ValueError("source_uri must not contain query or fragment")
    key = unquote(parsed.netloc + parsed.path)
    if any(char in key for char in ("\\", ":", "@", "\x00")):
        raise ValueError("invalid local source path")
    parts = key.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("invalid local source path")
    return Path(*parts)
