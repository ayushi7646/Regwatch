"""Structured I/O for the four agents. LLM outputs are validated against these models;
anything that does not validate is repaired once, then replaced by a safe fallback."""

from typing import Literal

from pydantic import BaseModel, Field

GapLabel = Literal["COMPLIANT", "PARTIAL_GAP", "FULL_GAP", "NOT_APPLICABLE"]


# --- Agent 1: Obligation Extractor ---
class ExtractedObligation(BaseModel):
    text: str = Field(min_length=10, description="The obligation restated as one clear requirement.")
    source_span: str = Field(min_length=10, description="Verbatim quote from the bulletin that creates the obligation.")
    effective_date: str | None = Field(None, description="ISO date if the bulletin states one, else null.")
    applicability: str = Field(description="Which entities the obligation applies to, as stated in the bulletin.")


class ExtractionOutput(BaseModel):
    obligations: list[ExtractedObligation]
    insufficient_context: bool = False


# --- Agent 3: Impact Analyst ---
class ClauseAssessment(BaseModel):
    chunk_id: str
    label: GapLabel
    reasoning: str = Field(min_length=10)
    policy_quote: str = Field(
        description="Verbatim quote from the policy clause supporting the label; empty if NOT_APPLICABLE."
    )
    bulletin_quote: str = Field(description="Verbatim quote from the obligation's bulletin text.")


class ImpactOutput(BaseModel):
    applies_to_company: bool
    applicability_reason: str
    assessments: list[ClauseAssessment]
    insufficient_context: bool = False


# --- Agent 4: Recommendation Writer ---
class RecommendationDraft(BaseModel):
    chunk_id: str
    action: str = Field(min_length=10, description="What must change in the policy.")
    proposed_text: str | None = Field(None, description="Suggested replacement or additional policy wording.")
    priority: Literal["HIGH", "MEDIUM", "LOW"]
    bulletin_quote: str
    policy_quote: str


class RecommendationOutput(BaseModel):
    recommendations: list[RecommendationDraft]
