import pytest

from packages.modules.ingestion.domain.knowledge_bases import validate_kb_id


def test_accepts_letters_numbers_underscores_and_hyphens():
    for value in ("kb", "KB1", "hr-policies", "hr_policies", "a", "9", "a" * 64):
        assert validate_kb_id(value) == value


def test_rejects_empty_and_overlong_ids():
    with pytest.raises(ValueError):
        validate_kb_id("")
    # 64 characters is the documented maximum, so 65 must be refused.
    with pytest.raises(ValueError):
        validate_kb_id("a" * 65)


def test_rejects_ids_that_do_not_start_with_a_letter_or_number():
    for value in ("-kb", "_kb"):
        with pytest.raises(ValueError):
            validate_kb_id(value)


def test_rejects_characters_that_are_unsafe_in_a_collection_name():
    for value in ("kb id", "kb/id", "kb.id", "kb:id", "kb*", "kb\n"):
        with pytest.raises(ValueError):
            validate_kb_id(value)


def test_rejects_non_string_values():
    for value in (None, 7, ["kb"], {"kb": 1}):
        with pytest.raises(ValueError):
            validate_kb_id(value)
