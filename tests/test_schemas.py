"""Validation rules for policy metadata and chunks."""

from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.app.domains.health.schemas import PolicyChunk, PolicyMetadata


def build_metadata(**overrides):
    values = {
        "insurer": "Example Insurer",
        "product_name": "Example Health",
        "source_path": "policy.pdf",
        "document_id": "a" * 64,
    }
    values.update(overrides)
    return PolicyMetadata(**values)


def test_metadata_defaults_to_health_domain():
    metadata = build_metadata()

    assert metadata.domain == "health"
    assert metadata.policy_version is None
    assert metadata.effective_date is None


def test_metadata_accepts_version_and_effective_date():
    metadata = build_metadata(policy_version="2.1", effective_date=date(2026, 4, 1))

    assert metadata.policy_version == "2.1"
    assert metadata.effective_date == date(2026, 4, 1)


def test_metadata_normalizes_source_path():
    metadata = build_metadata(source_path="./sub/../policy.pdf")

    assert metadata.source_path == str(Path("policy.pdf").resolve())


def test_metadata_rejects_other_domain():
    with pytest.raises(ValidationError, match="domain='health'"):
        build_metadata(domain="motor")


@pytest.mark.parametrize("field", ["insurer", "product_name", "document_id"])
def test_metadata_rejects_empty_required_text(field):
    with pytest.raises(ValidationError):
        build_metadata(**{field: ""})


def test_metadata_rejects_blank_source_path():
    with pytest.raises(ValidationError, match="source_path cannot be empty"):
        build_metadata(source_path="   ")


def test_metadata_is_frozen():
    metadata = build_metadata()

    with pytest.raises(ValidationError):
        metadata.insurer = "Other Insurer"


def test_chunk_rejects_page_end_before_start():
    metadata = build_metadata()

    with pytest.raises(ValidationError, match="page_end cannot precede page_start"):
        PolicyChunk(
            chunk_id="b" * 64,
            document_id=metadata.document_id,
            text="Clause text.",
            page_start=5,
            page_end=4,
            metadata=metadata,
        )


@pytest.mark.parametrize("page", [0, -1])
def test_chunk_rejects_page_below_one(page):
    metadata = build_metadata()

    with pytest.raises(ValidationError):
        PolicyChunk(
            chunk_id="b" * 64,
            document_id=metadata.document_id,
            text="Clause text.",
            page_start=page,
            page_end=1,
            metadata=metadata,
        )


def test_chunk_rejects_empty_text():
    metadata = build_metadata()

    with pytest.raises(ValidationError):
        PolicyChunk(
            chunk_id="b" * 64,
            document_id=metadata.document_id,
            text="",
            page_start=1,
            page_end=1,
            metadata=metadata,
        )
