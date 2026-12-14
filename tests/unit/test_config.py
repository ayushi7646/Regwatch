import pytest
from pydantic import ValidationError

from core.config import Settings


def test_env_vars_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGWATCH_QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setenv("REGWATCH_REDIS_TIMEOUT_S", "0.25")
    s = Settings(_env_file=None)
    assert s.qdrant_url == "http://qdrant:6333"
    assert s.redis_timeout_s == 0.25


def test_secrets_never_appear_in_repr_or_dump(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGWATCH_POSTGRES_DSN", "postgresql://u:supersecretpw@db/x")
    monkeypatch.setenv("REGWATCH_QDRANT_API_KEY", "qd-key-123")
    s = Settings(_env_file=None)
    assert "supersecretpw" not in repr(s)
    assert "qd-key-123" not in str(s.model_dump())
    assert s.postgres_dsn.get_secret_value().endswith("@db/x")


@pytest.mark.parametrize("bad", ["0", "-1", "abc"])
def test_rejects_non_positive_or_invalid_timeouts(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("REGWATCH_POSTGRES_TIMEOUT_S", bad)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_rejects_unknown_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGWATCH_ENVIRONMENT", "staging-ish")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_api_keys_parsed_from_comma_separated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGWATCH_API_KEYS", "key-one, key-two,,")
    s = Settings(_env_file=None)
    assert [k.get_secret_value() for k in s.api_keys] == ["key-one", "key-two"]
    assert "key-one" not in repr(s)
