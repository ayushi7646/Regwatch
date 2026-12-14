import pytest

from agents.citations import CitationStats, is_verified_quote
from agents.graph import build_result, obligation_verdict

SOURCE = (
    "6.1 The Company shall carry out periodic updation of KYC at least once every five years\nfor high-risk customers."
)


@pytest.mark.parametrize(
    "quote",
    [
        "shall carry out periodic updation of KYC",
        "once every five years for high-risk customers",  # spans a line break in the source
        "shall   carry out\tperiodic updation",  # extra whitespace in the quote
        "“shall carry out periodic updation of KYC”",  # wrapped in curly quotes
    ],
)
def test_verified_quotes(quote: str) -> None:
    assert is_verified_quote(quote, SOURCE, min_chars=12)


@pytest.mark.parametrize(
    "quote",
    [
        "shall carry out periodic updation of KYC every two years",  # altered fact
        "SHALL CARRY OUT PERIODIC UPDATION",  # case is not folded
        "shall carry out ... high-risk customers",  # ellipsis is not a quote
        "KYC",  # too short to be meaningful
        "",
        None,
    ],
)
def test_rejected_quotes(quote: str | None) -> None:
    assert not is_verified_quote(quote, SOURCE, min_chars=12)


def test_stats_pass_rate() -> None:
    s = CitationStats()
    s.record(True, "k", "r", "q")
    s.record(False, "k", "r", "bad")
    assert s.pass_rate == 0.5
    assert s.failures == [{"kind": "k", "ref": "r", "quote": "bad"}]
    assert CitationStats().pass_rate is None


@pytest.mark.parametrize(
    ("labels", "verdict"),
    [
        (["NOT_APPLICABLE", "FULL_GAP"], "FULL_GAP"),
        (["FULL_GAP", "PARTIAL_GAP"], "PARTIAL_GAP"),
        (["PARTIAL_GAP", "COMPLIANT"], "COMPLIANT"),
        (["NOT_APPLICABLE"], "NOT_APPLICABLE"),
        ([], "UNDETERMINED"),
    ],
)
def test_obligation_verdict(labels: list[str], verdict: str) -> None:
    assert obligation_verdict(labels) == verdict


def test_build_result_marks_unmatched_and_counts() -> None:
    state = {
        "bulletin_id": "b",
        "bulletin_title": "B",
        "obligations": [
            {"obligation_id": "OBL-001", "text": "t1", "source_span": "s", "source_chunk_id": "c"},
            {"obligation_id": "OBL-002", "text": "t2", "source_span": "s", "source_chunk_id": "c"},
        ],
        "unmatched": ["OBL-002"],
        "retrievals": {
            "OBL-001": {"mode": "hybrid_rerank", "degraded": False, "rejected": []},
            "OBL-002": {
                "mode": "hybrid_rerank",
                "degraded": False,
                "rejected": [{"chunk_id": "x", "rerank_score": -3.2}],
            },
        },
        "assessments": [{"obligation_id": "OBL-001", "label": "FULL_GAP", "citations_verified": True}],
        "recommendations": [{"obligation_id": "OBL-001"}],
        "citations": [
            {"stage": "a", "checked": 2, "verified": 1, "failures": []},
            {"stage": "write_recommendations_first_pass", "checked": 9, "verified": 0, "failures": []},
        ],
    }
    r = build_result(state)
    assert r["summary"]["verdicts"] == {"FULL_GAP": 1, "NO_AFFECTED_POLICY": 1}
    assert r["obligations"][1]["retrieval"]["best_rejected"] == {"chunk_id": "x", "rerank_score": -3.2}
    assert r["citation_verification"]["overall"]["checked"] == 2  # first pass excluded from overall


def test_unverified_compliant_label_becomes_needs_review() -> None:
    base = {
        "bulletin_id": "b",
        "bulletin_title": "B",
        "unmatched": [],
        "obligations": [{"obligation_id": "OBL-001", "text": "t", "source_span": "s", "source_chunk_id": "c"}],
        "retrievals": {"OBL-001": {"mode": "m", "degraded": False, "rejected": []}},
    }
    unverified = {
        **base,
        "assessments": [
            {"obligation_id": "OBL-001", "label": "COMPLIANT", "citations_verified": False},
            {"obligation_id": "OBL-001", "label": "NOT_APPLICABLE", "citations_verified": True},
        ],
    }
    assert build_result(unverified)["obligations"][0]["verdict"] == "NEEDS_REVIEW"
    mixed = {
        **base,
        "assessments": [
            {"obligation_id": "OBL-001", "label": "COMPLIANT", "citations_verified": False},
            {"obligation_id": "OBL-001", "label": "FULL_GAP", "citations_verified": True},
        ],
    }
    assert build_result(mixed)["obligations"][0]["verdict"] == "FULL_GAP"
