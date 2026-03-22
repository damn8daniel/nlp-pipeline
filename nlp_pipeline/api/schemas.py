"""Pydantic request / response schemas for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=100_000)


class BatchTextRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=128)


class ClassifyRequest(BatchTextRequest):
    model_name: str = "default"


class NERRequest(BatchTextRequest):
    model_name: str = "default"


class SentimentRequest(BatchTextRequest):
    model_name: str = "default"


class SummarizeRequest(TextRequest):
    method: str = Field("textrank", pattern="^(textrank|seq2seq)$")
    ratio: float = Field(0.3, ge=0.1, le=0.9)


class KeywordRequest(TextRequest):
    method: str = Field("rake", pattern="^(tfidf|rake|yake)$")
    top_k: int = Field(10, ge=1, le=50)


class LanguageRequest(BatchTextRequest):
    top_k: int = Field(1, ge=1, le=10)


class PreprocessRequest(BatchTextRequest):
    steps: list[str] | None = None


class TokenizeRequest(TextRequest):
    pass


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


class ClassifyResponse(BaseModel):
    predictions: list[int]
    labels: list[str] | None = None


class NERResponse(BaseModel):
    entities: list[list[dict]]


class SentimentResponse(BaseModel):
    predictions: list[int]
    labels: list[str] | None = None
    attention_weights: list[list[float]] | None = None


class SummarizeResponse(BaseModel):
    summary: str


class KeywordResponse(BaseModel):
    keywords: list[tuple[str, float]]


class LanguageResponse(BaseModel):
    results: list[list[dict]]


class PreprocessResponse(BaseModel):
    texts: list[str]


class TokenizeResponse(BaseModel):
    token_ids: list[int]
    tokens: list[str] | None = None


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
