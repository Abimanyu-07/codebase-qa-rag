from rag.retrieval import Hit, rrf_fuse


def hit(i: int) -> Hit:
    return Hit(id=i, path=f"f{i}.py", start_line=1, end_line=1,
               language="python", content="x", score=0.0)


def test_item_in_both_lists_ranks_first():
    vector_hits = [hit(1), hit(2), hit(3)]
    keyword_hits = [hit(3), hit(4)]
    fused = rrf_fuse([vector_hits, keyword_hits], top_n=4)
    assert fused[0].id == 3


def test_single_list_keeps_its_order():
    fused = rrf_fuse([[hit(1), hit(2), hit(3)]], top_n=3)
    assert [h.id for h in fused] == [1, 2, 3]