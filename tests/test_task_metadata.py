"""Metadata reading and validation for task repositories."""

from pathlib import Path

import pytest
import yaml

from swe_kernel_bench.task_metadata import TASK_FORMAT_VERSION, TaskMetadata
from metadata_fixtures import (
    PR_METADATA, VARIANT_METADATA, variant_dir as variant_dir, legacy_dir as legacy_dir,
)


def test_neither_half_validates_alone(variant_dir: Path):
    """The reason the merge lives in the loader rather than in each caller."""
    for half in (variant_dir / "metadata.yaml", variant_dir.parent / "metadata.yaml"):
        with pytest.raises(ValueError):
            TaskMetadata.model_validate(yaml.safe_load(half.read_text()))


def test_merged_metadata_validates(variant_dir: Path):
    metadata = TaskMetadata.load(variant_dir)
    assert metadata.pr_title == PR_METADATA["pr_title"]
    assert metadata.variant_key == VARIANT_METADATA["variant_key"]
    assert metadata.source_type == PR_METADATA["source_type"]   # inherited default


@pytest.mark.parametrize("directory_fixture", ["variant_dir", "legacy_dir"])
def test_unversioned_metadata_defaults_without_rewriting_files(directory_fixture, request):
    entry_directory = request.getfixturevalue(directory_fixture)
    metadata_paths = [entry_directory / "metadata.yaml", entry_directory.parent / "metadata.yaml"]
    original_contents = {path: path.read_bytes() for path in metadata_paths if path.exists()}

    metadata = TaskMetadata.read(entry_directory)
    assert metadata["task_format"] == TASK_FORMAT_VERSION
    assert TaskMetadata.load(entry_directory).task_format == TASK_FORMAT_VERSION
    assert {path: path.read_bytes() for path in original_contents} == original_contents


def test_explicit_task_format_validates(variant_dir: Path):
    (variant_dir / "metadata.yaml").write_text(yaml.safe_dump({**VARIANT_METADATA, "task_format": TASK_FORMAT_VERSION}))
    assert TaskMetadata.load(variant_dir).task_format == TASK_FORMAT_VERSION


@pytest.mark.parametrize("invalid_version", [0, 2, -1, "1", 1.0, True, None])
def test_unsupported_or_non_integer_task_format_is_rejected(variant_dir: Path, invalid_version):
    (variant_dir / "metadata.yaml").write_text(yaml.safe_dump({**VARIANT_METADATA, "task_format": invalid_version}))
    with pytest.raises(ValueError, match="task_format"):
        TaskMetadata.load(variant_dir)


def test_a_variant_overrides_a_pr_level_default(variant_dir: Path):
    """The reason source_type/target_type are defaults rather than identity: one PR's two
    optimizations can target different languages, so a variant must be able to disagree."""
    assert TaskMetadata.load(variant_dir).target_type == "cuda"


def test_a_legacy_entry_loads_through_the_same_path(legacy_dir: Path):
    """Its parent is the repo directory, which has no metadata.yaml, so the merge is a no-op."""
    metadata = TaskMetadata.load(legacy_dir)
    assert metadata.pr_title == PR_METADATA["pr_title"]


def test_the_variant_wins_a_disagreement(variant_dir: Path):
    (variant_dir / "metadata.yaml").write_text(yaml.safe_dump({**VARIANT_METADATA, "pr_title": "overridden"}))
    assert TaskMetadata.read(variant_dir)["pr_title"] == "overridden"


def test_a_pr_document_does_not_stand_in_for_a_missing_entry_document(variant_dir: Path):
    (variant_dir / "metadata.yaml").unlink()
    assert TaskMetadata.read(variant_dir) is None
    assert TaskMetadata.load(variant_dir) is None
