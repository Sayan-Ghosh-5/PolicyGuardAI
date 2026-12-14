"""Validated metadata shared by health-policy ingestion components."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, field_validator


class PolicyMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    domain: str = "health"
    insurer: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    policy_version: str | None = None
    effective_date: date | None = None
    source_path: str
    document_id: str = Field(min_length=1)

    @field_validator("domain")
    @classmethod
    def health_domain_only(cls, value: str) -> str:
        if value != "health":
            raise ValueError("Health policy metadata must use domain='health'")
        return value

    @field_validator("source_path")
    @classmethod
    def normalize_source(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source_path cannot be empty")
        return str(Path(value).expanduser().resolve())


class PolicyChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    heading: str = ""
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    metadata: PolicyMetadata

    @field_validator("page_end")
    @classmethod
    def end_after_start(cls, value: int, info):
        start = info.data.get("page_start")
        if start is not None and value < start:
            raise ValueError("page_end cannot precede page_start")
        return value
