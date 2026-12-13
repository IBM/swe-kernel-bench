"""Task metadata schemas and YAML loading."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field
from swe_kernel_bench.output_layout import OutputLayout


TASK_FORMAT_VERSION = 1


class Focus(BaseModel):
    """The target, source baseline and exclusions defining a task's scope."""

    model_config = ConfigDict(extra="allow")

    target: str = Field(min_length=1)           # the kernel/function/code path that is the AFTER
    source_baseline: str = Field(min_length=1)  # what the BEFORE is, and where it comes from
    exclusions: list[str]


def _read_yaml_mapping(path: Path) -> dict | None:
    """The YAML mapping at `path`, or None if there is no file there."""
    if not path.exists():
        return None
    return yaml.safe_load(path.read_text()) or {}


class TaskMetadata(BaseModel):
    """Task description, upstream attribution and execution requirements."""

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    task_format: int = Field(
        default=TASK_FORMAT_VERSION, strict=True, ge=TASK_FORMAT_VERSION, le=TASK_FORMAT_VERSION,
    )
    name: str
    pr_url: str
    repo: str
    pr_title: str
    description: str
    source_type: str
    target_type: str
    architecture: str | None = None
    category: str | None = None
    # Multiple tasks from one PR are distinguished by their variant key and scope.
    variant_key: str | None = None
    focus: Focus | None = None
    # Source-baseline compile modes to time (labels from driver_utils._COMPILE_MODES); absent => all.
    # Set to skip the max-autotune modes on an entry whose per-workload shapes re-autotune for hours.
    source_compile_modes: list[str] | None = None
    # Required consumer layouts only; absent means alternate strides are allowed.
    output_layouts: list[OutputLayout] = Field(default_factory=list)

    @staticmethod
    def read(entry_dir: Path) -> dict | None:
        """An entry's metadata mapping, merged with the PR-level fields it inherits.

        Returns None when the entry has no metadata.yaml of its own: a PR directory's file describes
        the PR, so it never stands in for a missing entry document.

        The merge is shallow and the entry wins. Self-contained released metadata and entries
        sharing their PR's metadata use the same reader.

        Unversioned metadata uses today's task contract. Defaulting on read makes exports explicit
        without rewriting the measured task corpus.
        """
        entry_directory = Path(entry_dir)
        own_metadata = _read_yaml_mapping(entry_directory / "metadata.yaml")
        if own_metadata is None:
            return None
        merged_metadata = {
            **(_read_yaml_mapping(entry_directory.parent / "metadata.yaml") or {}),
            **own_metadata,
        }
        merged_metadata.setdefault("task_format", TASK_FORMAT_VERSION)
        return merged_metadata

    @classmethod
    def load(cls, entry_dir: Path) -> "TaskMetadata | None":
        """Validate the entry's merged metadata, or None if the entry has no metadata.yaml.

        Shared PR fields are merged before validation so task descriptions can use either layout.
        """
        merged = cls.read(entry_dir)
        return None if merged is None else cls.model_validate(merged)
