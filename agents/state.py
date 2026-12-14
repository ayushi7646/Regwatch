"""Graph state. Only JSON-serialisable values live here, so Postgres checkpoints can be
resumed or inspected by any process without unpickling custom classes. Agents validate
these dicts into pydantic models at their boundaries."""

import operator
from typing import Annotated, TypedDict


class PipelineState(TypedDict, total=False):
    run_id: str
    request_id: str
    bulletin_id: str
    bulletin_title: str
    company_profile: str

    obligations: list[dict]  # extracted + verified obligations
    dropped_obligations: list[dict]  # extracted but source span failed verification
    obligations_truncated: bool
    retrievals: dict[str, dict]  # obligation_id -> RetrievalResult dict
    unmatched: list[str]  # obligation ids with no clause above the rerank threshold
    assessments: list[dict]  # one per obligation-clause pair
    recommendations: list[dict]

    citations: Annotated[list[dict], operator.add]  # CitationStats per stage
    errors: Annotated[list[dict], operator.add]
    injection_flags: Annotated[list[dict], operator.add]
    stage_metrics: Annotated[list[dict], operator.add]

    failed_stage: str | None
    status: str
    result: dict
