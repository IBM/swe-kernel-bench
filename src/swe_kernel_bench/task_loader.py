"""Discover and load task metadata and file paths."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import yaml

from swe_kernel_bench.entries import TaskID, list_entries
from swe_kernel_bench.task_metadata import TaskMetadata
from swe_kernel_bench.release_manifest import ReleaseManifest
from swe_kernel_bench.schema import IMPL_FILES, TASK_FILES
from swe_kernel_bench.task_evaluation import TaskEvaluation


@dataclass(frozen=True)
class Task:
    """A task's identity, typed metadata and implementation file paths."""

    id: TaskID
    metadata: TaskMetadata

    @classmethod
    def load(cls, task_id: TaskID) -> Task:
        """Validate the task's files and metadata, preserving additional metadata fields."""
        for filename in TASK_FILES:
            task_file = task_id.dir / filename
            if not task_file.is_file():
                raise FileNotFoundError(f"Task {task_id}: required file missing: {task_file}")

        try:
            metadata = TaskMetadata.load(task_id.dir)
        except (TypeError, yaml.YAMLError) as exception:
            raise ValueError(f"Task {task_id}: invalid metadata at {task_id.metadata_file}") from exception
        if metadata is None:
            raise ValueError(f"Task {task_id}: metadata missing at {task_id.metadata_file}")
        return cls(id=task_id, metadata=metadata)

    @property
    def source_file(self) -> Path:
        return self.id.source_file

    @property
    def target_file(self) -> Path:
        return self.id.target_file

    @property
    def infra_file(self) -> Path:
        return self.id.infra_file

    def get_evaluation(self) -> TaskEvaluation:
        """Read this task's recorded source-versus-target measurements."""
        return TaskEvaluation.load(self.id.target_result_file)

    def content_hash(self) -> str:
        """Hash the implementation files and canonical task identity metadata."""
        identity_fields = {
            "task_format", "source_type", "target_type", "architecture",
        }
        metadata = self.metadata
        if metadata.output_layouts:
            identity_fields.add("output_layouts")
        identity_metadata = metadata.model_dump(
            mode="json", include=identity_fields,
        )
        components = {
            filename: (self.id.dir / filename).read_bytes() for filename in IMPL_FILES
        }
        components["metadata"] = json.dumps(
            identity_metadata, sort_keys=True, separators=(",", ":"),
        ).encode()
        content_digest = hashlib.sha256()
        # Length framing distinguishes file names and contents even when their bytes overlap.
        for component_name, component_content in components.items():
            for segment in (component_name.encode(), component_content):
                content_digest.update(len(segment).to_bytes(8, "big"))
                content_digest.update(segment)
        return content_digest.hexdigest()


class TaskRepo:
    """A task repository loaded from a filesystem path, with tasks retained in registry order."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Task root does not exist: {self.path}")
        if not self.path.is_dir():
            raise NotADirectoryError(f"Task root is not a directory: {self.path}")
        self.tasks: tuple[Task, ...] = tuple(
            Task.load(task_id) for task_id in list_entries(self.path)
        )

    def get_task(self, task_id: str) -> Task:
        """Return a task held by this repository."""
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise ValueError(f"Unknown task {task_id!r} under {self.path}")

    def get_manifest(self) -> ReleaseManifest:
        """Read this released repository's inventory and validate its task roster."""
        manifest = ReleaseManifest.read(self.path / "manifest.json")
        if {entry.entry_id for entry in manifest.entries} != {task.id for task in self.tasks}:
            raise ValueError(f"Release manifest does not match the tasks under {self.path}")
        return manifest

    def create_manifest(self, version: str, previous: TaskRepo | None) -> ReleaseManifest:
        """Generate release version records for the tasks held by this repository."""
        return ReleaseManifest.build(self.tasks, version, previous)
