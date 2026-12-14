from core.logging import REDACTED, redact_secrets


def test_redacts_top_level_and_nested_secret_fields() -> None:
    event = {
        "event": "llm_call",
        "api_key": "sk-live-abc",
        "provider": "gemini",
        "headers": {"Authorization": "Bearer xyz", "accept": "json"},
        "attempts": [{"token": "t1", "status": 429}],
    }
    out = redact_secrets(None, "info", event)
    assert out["api_key"] == REDACTED
    assert out["headers"]["Authorization"] == REDACTED
    assert out["headers"]["accept"] == "json"
    assert out["attempts"][0] == {"token": REDACTED, "status": 429}
    assert out["provider"] == "gemini"


def test_non_secret_fields_untouched() -> None:
    event = {"event": "x", "request_id": "abc", "duration_ms": 1.2}
    assert redact_secrets(None, "info", dict(event)) == event
