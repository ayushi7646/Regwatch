import pytest

from retrieval.rrf import reciprocal_rank_fusion


def test_scores_match_hand_computation() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 62)
    assert fused["d"] == pytest.approx(1 / 63)


def test_documents_in_both_lists_beat_single_list_top_hits() -> None:
    order = [d for d, _ in reciprocal_rank_fusion([["x", "shared"], ["y", "shared"]], k=60)]
    assert order[0] == "shared"


def test_small_k_lets_one_ranker_dominate() -> None:
    # 'top' is #1 in one list only; 'both' is #4 in two lists.
    lists = [["top", "p", "p2", "both"], ["q", "r", "r2", "both"]]
    small = dict(reciprocal_rank_fusion(lists, k=1))
    assert small["top"] > small["both"]  # 1/2 > 2/5
    assert reciprocal_rank_fusion(lists, k=60)[0][0] == "both"  # 2/64 > 1/61


def test_ties_are_deterministic() -> None:
    a = reciprocal_rank_fusion([["m", "n"], ["n", "m"]], k=60)
    b = reciprocal_rank_fusion([["n", "m"], ["m", "n"]], k=60)
    assert a == b
    assert [d for d, _ in a] == ["m", "n"]  # equal score and best rank -> id order


def test_duplicate_ids_within_one_ranking_count_once() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 63)  # b keeps its position in the list


def test_limit_and_empty_inputs() -> None:
    assert reciprocal_rank_fusion([["a", "b", "c"]], limit=2) == reciprocal_rank_fusion([["a", "b", "c"]])[:2]
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], ["a"]]) == [("a", pytest.approx(1 / 61))]


def test_rejects_invalid_k() -> None:
    with pytest.raises(ValueError, match="k must be"):
        reciprocal_rank_fusion([["a"]], k=0)
