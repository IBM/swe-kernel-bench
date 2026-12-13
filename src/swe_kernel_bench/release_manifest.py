"""Per-task versions and the inventory of a task release."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from swe_kernel_bench.task_loader import Task, TaskRepo


class ReleaseTask(BaseModel):
    """A versioned task identified by its stable repository path."""

    model_config = ConfigDict(extra="forbid")

    entry_id: str = Field(min_length=1)
    revision: int = Field(strict=True, ge=1)


class ReleaseManifest(BaseModel):
    """Task versions belonging to one release tag."""

    model_config = ConfigDict(extra="forbid")

    manifest_format: int = Field(default=1, strict=True, ge=1, le=1)
    version: str = Field(min_length=1)
    entries: list[ReleaseTask]

    @model_validator(mode="after")
    def validate_task_ids(self) -> ReleaseManifest:
        task_ids = [entry.entry_id for entry in self.entries]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("Release manifest contains duplicate task IDs")
        return self

    @classmethod
    def build(
        cls, tasks: Iterable[Task], version: str, previous: TaskRepo | None,
    ) -> ReleaseManifest:
        """Derive revisions by comparing task content with the preceding release."""
        tasks_by_id = {}
        for task in tasks:
            task_id = str(task.id)
            if task_id in tasks_by_id:
                raise ValueError(f"Duplicate task ID: {task_id}")
            tasks_by_id[task_id] = task
        previous_manifest = None if previous is None else previous.get_manifest()
        previous_by_id = {} if previous_manifest is None else {
            entry.entry_id: entry for entry in previous_manifest.entries
        }
        missing_ids = sorted(previous_by_id.keys() - tasks_by_id.keys())
        if missing_ids:
            raise ValueError(f"Previously versioned tasks are missing: {', '.join(missing_ids)}")

        entries = []
        for task_id, task in sorted(tasks_by_id.items()):
            content_hash = task.content_hash()
            previous_entry = previous_by_id.get(task_id)
            content_changed = previous_entry is not None and (
                content_hash != previous.get_task(task_id).content_hash()
            )
            if previous_manifest is not None and previous_manifest.version == version:
                if previous_entry is None or content_changed:
                    raise ValueError(f"Task {task_id}: content changed within release {version}")
            entries.append(ReleaseTask(
                entry_id=task_id,
                revision=1 if previous_entry is None else previous_entry.revision + int(content_changed),
            ))
        return cls(version=version, entries=entries)

    @classmethod
    def read(cls, path: Path | str) -> ReleaseManifest:
        """Load and validate a release inventory containing task IDs and revisions."""
        metadata = json.loads(Path(path).read_text())
        if not isinstance(metadata, dict) or "manifest_format" not in metadata:
            raise ValueError("Manifest has no recorded task revisions")
        return cls.model_validate(metadata)

    def write(self, path: Path | str) -> None:
        """Write the release inventory as JSON."""
        Path(path).write_text(self.model_dump_json(indent=2) + "\n")

    def changelog_content(self, path: Path | str, previous: ReleaseManifest | None) -> str:
        """Validate release continuity and render added and revised task IDs."""
        changelog_path = Path(path)
        existing_content = changelog_path.read_text() if changelog_path.exists() else "# Release changelog\n"
        heading = f"## {self.version}"
        previous_revisions = {} if previous is None else {
            entry.entry_id: entry.revision for entry in previous.entries
        }
        if previous is not None and f"## {previous.version}" not in existing_content.splitlines():
            raise ValueError("Previous release is missing from the changelog")
        if previous is not None and previous.version == self.version:
            current_revisions = {entry.entry_id: entry.revision for entry in self.entries}
            if previous_revisions != current_revisions:
                raise ValueError("Changelog does not match the already recorded release")
            return existing_content
        if heading in existing_content.splitlines():
            raise ValueError(f"Release {self.version} is already recorded in the changelog")
        changed_tasks = [entry for entry in sorted(self.entries, key=lambda entry: entry.entry_id)
                         if previous_revisions.get(entry.entry_id) != entry.revision]
        section_lines = [heading, ""]
        if changed_tasks:
            section_lines.extend(["| Task ID | Revision |", "| --- | --- |"])
            section_lines.extend(f"| {entry.entry_id} | {entry.revision} |" for entry in changed_tasks)
        else:
            section_lines.append("No task revisions changed.")
        separator = "\n" if existing_content.endswith("\n") else "\n\n"
        return existing_content + separator + "\n".join(section_lines) + "\n"

    def write_changelog(self, path: Path | str, previous: ReleaseManifest | None) -> None:
        """Append the release's added and revised task IDs without repeating unchanged tasks."""
        Path(path).write_text(self.changelog_content(path, previous))

    def get_task(self, task_id: str) -> ReleaseTask:
        """Return the version record belonging to the supplied task ID."""
        for entry in self.entries:
            if entry.entry_id == task_id:
                return entry
        raise ValueError(f"Unknown task {task_id!r} in release {self.version}")
