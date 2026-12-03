"""Knowledge-base identifiers shared by the API and asynchronous workers."""

import re

_KB_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _validate_identifier(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not _KB_ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"{field_name} must be 1-64 characters of letters, numbers, underscores, or hyphens, "
            "and must start with a letter or number"
        )
    return value


def validate_kb_id(value: object) -> str:
    """Return a Qdrant-safe KB ID or reject an invalid routing key."""
    return _validate_identifier(value, field_name="kb_id")


def validate_tenant_id(value: object) -> str:
    """Return a Qdrant-safe tenant collection name."""
    return _validate_identifier(value, field_name="tenant_id")
