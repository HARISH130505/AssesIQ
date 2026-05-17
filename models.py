"""
Pydantic models for strict API schema compliance.
Schema violations are catastrophic for the automated evaluator.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator
from typing import List, Optional


# ──────────────────────────────────────────────────
# Request Models
# ──────────────────────────────────────────────────


class Message(BaseModel):
    """A single message in the conversation."""
    role: str = Field(..., description="Either 'user' or 'assistant'")
    content: str = Field(..., description="Message content")

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        if v not in ("user", "assistant"):
            raise ValueError("role must be 'user' or 'assistant'")
        return v


class ChatRequest(BaseModel):
    """Incoming chat request with full conversation history."""
    messages: List[Message] = Field(
        ..., min_length=1, description="Full conversation history"
    )


# ──────────────────────────────────────────────────
# Response Models
# ──────────────────────────────────────────────────


class Recommendation(BaseModel):
    """A single grounded assessment recommendation."""
    name: str = Field(..., description="Assessment name from catalog")
    url: str = Field(..., description="Assessment URL from catalog")
    test_type: str = Field(..., description="Assessment type")


class ChatResponse(BaseModel):
    """
    Strict evaluator-compliant response schema.
    recommendations ALWAYS exists (empty list when clarifying/refusing).
    end_of_conversation ALWAYS boolean.
    """
    reply: str = Field(..., description="Assistant's conversational response")
    recommendations: List[Recommendation] = Field(
        default_factory=list,
        description="Grounded recommendations (empty during clarification/refusal)"
    )
    end_of_conversation: bool = Field(
        default=False,
        description="Whether the conversation has reached a conclusion"
    )

    @field_validator("recommendations")
    @classmethod
    def validate_recommendations_length(
        cls, v: List[Recommendation]
    ) -> List[Recommendation]:
        if len(v) > 10:
            return v[:10]  # Hard cap at 10
        return v


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "ok"


# ──────────────────────────────────────────────────
# Internal Models (not exposed via API)
# ──────────────────────────────────────────────────


class ExtractedIntent(BaseModel):
    """Structured hiring constraints extracted from conversation."""
    role: Optional[str] = None
    seniority: Optional[str] = None
    technical_skills: List[str] = Field(default_factory=list)
    soft_skills: List[str] = Field(default_factory=list)
    needs_personality: bool = False
    needs_cognitive: bool = False
    needs_behavioral: bool = False
    needs_technical: bool = False
    needs_simulation: bool = False
    constraints: List[str] = Field(default_factory=list)
    clarifications_missing: List[str] = Field(default_factory=list)
    comparison_request: Optional[str] = None
    is_off_topic: bool = False
    is_prompt_injection: bool = False
    raw_query: str = ""
    confidence: float = 0.0


class CatalogEntry(BaseModel):
    """A single assessment in the catalog."""
    id: int
    name: str
    url: str
    description: str
    test_type: str
    remote_testing: bool = True
    adaptive_irt: bool = False
    duration: str = ""
    skills: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    search_text: str = ""
