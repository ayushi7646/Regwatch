from retrieval.bm25 import BM25Encoder


def enc() -> BM25Encoder:
    return BM25Encoder(k1=1.2, b=0.75, avg_doc_len=20)


def test_tokenize_lowercases_stems_and_drops_stopwords() -> None:
    assert enc().tokenize("The Company shall report Incidents") == ["compani", "report", "incid"]


def test_same_stem_maps_to_same_term() -> None:
    e = enc()
    assert e.encode_query("reporting")[0] == e.encode_query("reports")[0]


def test_tf_saturates() -> None:
    e = enc()
    one = dict(zip(*e.encode_document("audit"), strict=True))
    many = dict(zip(*e.encode_document("audit " * 50), strict=True))
    (tid,) = one
    assert many[tid] > one[tid]
    assert many[tid] < e.k1 + 1  # bounded by k1 + 1


def test_longer_documents_get_lower_weight_for_same_tf() -> None:
    e = enc()
    short = dict(zip(*e.encode_document("audit trail"), strict=True))
    long_ = dict(zip(*e.encode_document("audit trail " + "filler words " * 40), strict=True))
    tid = e.term_id("audit")
    assert long_[tid] < short[tid]


def test_query_weights_are_binary_and_indices_sorted() -> None:
    idx, vals = enc().encode_query("audit audit trail")
    assert vals == [1.0, 1.0]
    assert idx == sorted(idx)


def test_empty_text() -> None:
    assert enc().encode_document("the and of") == ([], [])
