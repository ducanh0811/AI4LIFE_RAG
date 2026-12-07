from pathlib import Path

import pytest

from packages.modules.ingestion.domain.chunking import NormalizedText
from packages.modules.ingestion.services.chunking.book_source import (
    BookSourceParser,
    resolve_processing_profile,
)


def parse(text):
    return BookSourceParser().parse(NormalizedText(text=text))


def test_book_numeric_heading_hierarchy():
    source = """# Chương 2: Cơ sở kỹ thuật
## 2.1 Các khái niệm
## 2.1.1 Thông tin, dữ liệu
## Thông tin
Thông tin có ý nghĩa.
## Dữ liệu
Dữ liệu biểu diễn thông tin.
## 2.1.2 Truyền thông
Trao đổi dữ liệu.
## 2.2 Chế độ truyền
Một chế độ khác.
"""
    result = parse(source)
    assert result.units[0].heading_path == (
        "Chương 2: Cơ sở kỹ thuật", "2.1 Các khái niệm",
        "2.1.1 Thông tin, dữ liệu", "Thông tin",
    )
    assert result.units[1].heading_path[-2:] == ("2.1.1 Thông tin, dữ liệu", "Dữ liệu")
    assert result.units[2].heading_path == (
        "Chương 2: Cơ sở kỹ thuật", "2.1 Các khái niệm", "2.1.2 Truyền thông",
    )
    assert result.units[3].heading_path == ("Chương 2: Cơ sở kỹ thuật", "2.2 Chế độ truyền")


def test_sentence_ids_and_source_offsets_across_pages():
    source = """<!-- page 4 -->
# Lời nói đầu
😀 Truyền thông giữ nguyên

<!-- page 5 -->

mạch dữ liệu. Câu thứ hai!

Đoạn tiếp theo không có dấu kết thúc
"""
    result = parse(source)
    assert [u.sentence_id for u in result.units] == [1, 2, 3]
    assert result.units[0].pages == (4, 5)
    assert result.units[1].pages == (5,)
    assert "mạch dữ liệu." in result.units[0].text
    assert result.units[0].text.startswith("😀 Truyền thông")
    for unit in result.units:
        assert source[unit.start_offset:unit.end_offset] == unit.text
    assert "[1]" in result.numbered_text
    assert "[2] Câu thứ hai!" in result.numbered_text


def test_abbreviations_decimals_and_math_are_not_split():
    source = (
        "PGS.TS. Sơn mô tả IEEE 802.3, v.v. cùng tốc độ 1.25 Mbit/s. "
        "Công thức $x=1.2$ và `a.b()` được giữ. "
        "Xem [tài liệu](https://example.com/a.b?q=x.y). Câu cuối."
    )
    result = parse(source)
    assert len(result.units) == 4
    assert result.units[0].text.endswith("1.25 Mbit/s.")
    assert "v.v." in result.units[0].text
    assert "https://example.com/a.b?q=x.y" in result.units[2].text


def test_protected_blocks_keep_body():
    source = """# Chương 1
Một câu.

| Tên | Giá trị |
| --- | --- |
| A | 1.25 |

- Mục một. Có hai câu.
- Mục hai.

```python
x = 1.25
print(x)
```

$$
E = m c^2
$$

![Mạng](network.png)

*Hình 1.1: Cấu trúc mạng. Có hai trạm.*

Câu cuối.
"""
    result = parse(source)
    kinds = [u.kind for u in result.units]
    assert kinds == ["prose", "table", "list", "code", "math", "figure", "prose"]
    assert [u.sentence_id for u in result.units if u.kind == "prose"] == [1, 2]
    assert [u.unit_id for u in result.units] == list(range(1, 8))
    assert "Hình 1.1" in result.units[-2].text
    for unit in result.units:
        assert source[unit.start_offset:unit.end_offset] == unit.text


def test_profile_requires_exact_resolved_source(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    book = root / "Mang-truyen-thong-cong-nghiep.md"
    other = tmp_path / "elsewhere" / book.name
    assert resolve_processing_profile(book, "auto", data_root=root) == "industrial_networks_llm_v1"
    assert resolve_processing_profile(book, "default", data_root=root) == "default"
    assert resolve_processing_profile(other, "auto", data_root=root) == "default"
    with pytest.raises(ValueError, match="only.*Mang-truyen"):
        resolve_processing_profile(other, "industrial_networks_llm_v1", data_root=root)
    with pytest.raises(ValueError, match="profile"):
        resolve_processing_profile(book, "unknown", data_root=root)


def test_preface_remains_searchable():
    source = "<!-- page 4 -->\n# Lời nói đầu\nPhân tán, mềm hóa và chuẩn hóa.\n"
    result = parse(source)
    assert len(result.units) == 1
    assert "Phân tán" in result.units[0].text
    assert result.units[0].pages == (4,)
    assert result.units[0].heading_path == ("Lời nói đầu",)


def test_every_indexable_source_unit_is_accounted_for():
    result = parse("<!-- page 1 -->\n# Mục\nCâu A. Câu B!\n\n---\n\n> Một trích dẫn.\n")
    assert [u.kind for u in result.units] == ["prose", "prose", "other", "other"]
    assert [u.text for u in result.units[:2]] == ["Câu A.", "Câu B!"]
    assert result.units[2].text == "---"
    assert result.units[3].text == "> Một trích dẫn."


def test_real_book_source_mapping_is_stable_and_preserves_preface():
    path = Path(__file__).resolve().parents[2] / "data/Mang-truyen-thong-cong-nghiep.md"
    if not path.exists():
        pytest.skip("Local reference book is not distributed with the repository")
    source = path.read_text(encoding="utf-8")
    result = parse(source)
    assert len(result.units) > 1000
    prose = [u for u in result.units if u.kind == "prose"]
    assert [u.sentence_id for u in prose] == list(range(1, len(prose) + 1))
    assert all(source[u.start_offset:u.end_offset] == u.text for u in result.units)
    assert any(4 in u.pages and "phân tán, mềm hóa và chuẩn hóa" in u.text for u in prose)
    assert max(p for u in result.units for p in u.pages) == 271
