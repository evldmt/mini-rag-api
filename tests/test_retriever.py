from app.retriever import BM25Index, Chunk, tokenize


def make():
    idx = BM25Index()
    idx.add(Chunk("a", 0, "The studio opens at 10 am every day."))
    idx.add(Chunk("b", 0, "Haircut price is 150000 sum."))
    idx.add(Chunk("c", 0, "Студия находится в Юнусабаде."))
    return idx


def test_tokenize_unicode():
    assert tokenize("Привет, World!") == ["привет", "world"]


def test_ranks_relevant_first():
    assert make().search("haircut price")[0].chunk.doc_id == "b"


def test_cyrillic_query():
    assert make().search("где студия Юнусабаде")[0].chunk.doc_id == "c"


def test_no_match_and_empty():
    assert make().search("quantum") == []
    assert BM25Index().search("x") == []


def test_remove_doc():
    idx = make()
    assert idx.remove_doc("b") == 1
    assert idx.search("haircut") == []
