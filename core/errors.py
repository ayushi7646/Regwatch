"""Domain errors that map to clear HTTP responses."""


class RegWatchError(Exception):
    status_code = 500
    public_message = "Internal error"


class DependencyUnavailableError(RegWatchError):
    """A backing service (Qdrant, Postgres) is unreachable."""

    status_code = 503

    def __init__(self, dependency: str, detail: str) -> None:
        super().__init__(f"{dependency}: {detail}")
        self.dependency = dependency
        self.public_message = f"{dependency} is unavailable: {detail}. Retry shortly."


class EmbeddingModelMismatchError(RegWatchError):
    """Index was built with a different embedding model than the one configured now."""

    status_code = 500

    def __init__(self, indexed: str, configured: str) -> None:
        super().__init__(f"index built with {indexed!r}, querying with {configured!r}")
        self.public_message = (
            f"Embedding model mismatch: index built with '{indexed}', service configured with "
            f"'{configured}'. Re-ingest the corpus or fix REGWATCH_EMBEDDING_MODEL."
        )


class NotFoundError(RegWatchError):
    status_code = 404

    def __init__(self, what: str) -> None:
        super().__init__(what)
        self.public_message = f"{what} not found"


class InvalidInputError(RegWatchError):
    status_code = 422

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.public_message = message
        self.status_code = status_code
