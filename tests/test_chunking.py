import pytest
from app.chunking import chunk_text


def test_empty():
    assert chunk_text("   ") == []


def test_overlap():
    words = " ".join(str(i) for i in range(10))
    chunks = chunk_text(words, size=4, overlap=2)
    assert chunks[0] == "0 1 2 3" and chunks[1] == "2 3 4 5"
    assert chunks[-1].endswith("9")


def test_short_text_single_chunk():
    assert chunk_text("a b c", size=10, overlap=2) == ["a b c"]


@pytest.mark.parametrize("size,overlap", [(0, 0), (5, 5), (5, -1)])
def test_bad_params(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("x", size, overlap)
