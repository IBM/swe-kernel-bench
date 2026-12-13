"""Release revisions follow task content and preserve recorded release history."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

from swe_kernel_bench import Task, TaskRepo
from swe_kernel_bench.entries import TaskID
from swe_kernel_bench.release_manifest import ReleaseManifest, ReleaseTask


@pytest.fixture
def task_root(tmp_path: Path) -> Path:
    entry_directory = tmp_path / "tasks" / "owner_repo" / "42" / "e0"
    entry_directory.mkdir(parents=True)
    metadata = {
        "name": "row_sum",
        "pr_url": "https://github.com/owner/repo/pull/42",
        "repo": "owner/repo",
        "pr_title": "Fuse row reduction",
        "description": "Reduce each row.",
        "source_type": "pytorch",
        "target_type": "triton",
        "architecture": "sm80+",
    }
    (entry_directory / "metadata.yaml").write_text(yaml.safe_dump(metadata))
    (entry_directory / "__init__.py").write_text("")
    (entry_directory / "source.py").write_text(
        "def source_impl(value):\n    return sum(value)\n"
    )
    (entry_directory / "target.py").write_text(
        "def optimized_impl(value):\n    return sum(value)\n"
    )
    (entry_directory / "infra.py").write_text(
        "from dataclasses import dataclass\n\n"
        "@dataclass\nclass Workload:\n    name: str\n    size: int\n\n"
        "FULL_WORKLOADS = [Workload('small', 8)]\n"
        "QUICK_WORKLOADS = FULL_WORKLOADS[:1]\n\n"
        "def generate_inputs(workload, device='cuda'):\n"
        "    return {'value': list(range(workload.size))}\n"
    )
    return tmp_path / "tasks"


@pytest.fixture
def task(task_root: Path) -> Task:
    return TaskRepo(task_root).get_task("owner_repo/42/e0")


def snapshot_release(task_root: Path, release_root: Path, manifest: ReleaseManifest) -> TaskRepo:
    """Keep prior release files separate from the current task files being edited."""
    shutil.copytree(task_root, release_root)
    manifest.write(release_root / "manifest.json")
    return TaskRepo(release_root)


@pytest.fixture
def previous_repo(task_root: Path, tmp_path: Path) -> TaskRepo:
    manifest = TaskRepo(task_root).create_manifest("bench-v4", None)
    return snapshot_release(task_root, tmp_path / "previous-release", manifest)


def test_hash_is_independent_of_root_and_yaml_serialization(task: Task, tmp_path: Path):
    relocated_root = tmp_path / "relocated"
    shutil.copytree(task.id.dir.parents[2], relocated_root)
    metadata_path = relocated_root / "owner_repo/42/e0/metadata.yaml"
    metadata = yaml.safe_load(metadata_path.read_text())
    metadata["task_format"] = 1
    metadata["source_compile_modes"] = None
    metadata_path.write_text(yaml.safe_dump(dict(reversed(list(metadata.items())))))

    relocated_task = Task.load(TaskID(str(task.id), relocated_root))
    assert relocated_task.content_hash() == task.content_hash()


@pytest.mark.parametrize("filename", ["source.py", "target.py", "infra.py"])
def test_each_executable_file_changes_the_hash(task: Task, filename: str):
    initial_hash = task.content_hash()
    implementation_path = task.id.dir / filename
    implementation_path.write_text(implementation_path.read_text() + "\n# updated code\n")

    assert task.content_hash() != initial_hash


def test_hash_distinguishes_file_boundaries(task: Task):
    task.source_file.write_text("pass\n")
    task.target_file.write_text("pass\npass\n")
    initial_hash = task.content_hash()
    task.source_file.write_text("pass\npass\n")
    task.target_file.write_text("pass\n")

    assert task.content_hash() != initial_hash


@pytest.mark.parametrize("field_name, updated_value", [
    ("source_type", "cuda"),
    ("target_type", "cuda"),
    ("architecture", "sm90+"),
])
def test_task_identity_metadata_changes_the_hash(task: Task, field_name: str, updated_value):
    initial_hash = task.content_hash()
    setattr(task.metadata, field_name, updated_value)

    assert task.content_hash() != initial_hash


def test_metadata_rejects_unrecognized_task_contract(task: Task):
    with pytest.raises(ValueError):
        task.metadata.task_format = 2


@pytest.mark.parametrize("source_compile_modes", [[], ["compile_default"]])
def test_baseline_collection_preserves_task_version(
    task: Task, previous_repo: TaskRepo, source_compile_modes: list[str],
):
    previous_task_version = previous_repo.get_manifest().get_task(str(task.id))
    previous_hash = previous_repo.get_task(str(task.id)).content_hash()
    task.metadata.source_compile_modes = source_compile_modes

    next_manifest = ReleaseManifest.build([task], "bench-v5", previous_repo)

    assert next_manifest.get_task(str(task.id)) == previous_task_version
    assert task.content_hash() == previous_hash


def test_prose_provenance_and_results_leave_hash_unchanged(task: Task):
    initial_hash = task.content_hash()
    descriptive_updates = {
        "name": "Reworded name",
        "description": "Reworded operation description.",
        "pr_title": "Reworded upstream title",
        "pr_url": "https://github.com/owner/repo/pull/43",
        "repo": "other/repository",
        "category": "kernel_optimize",
        "variant_key": "new_description",
        "focus": {"target": "Reworded target", "source_baseline": "Reworded source", "exclusions": []},
        "provenance": {"extraction": {"model": "updated-model", "cost_usd": 1.0}},
        "additional_note": "New descriptive field",
    }
    for field_name, field_value in descriptive_updates.items():
        setattr(task.metadata, field_name, field_value)
    results_directory = task.id.dir / "results"
    results_directory.mkdir()
    (results_directory / "target.json").write_text('{"speedup": 99}')
    task.id.init_file.write_text("raise AssertionError('marker was imported')\n")

    assert task.content_hash() == initial_hash


def test_manifest_revisions_track_changes_and_additions_once(
    task: Task, task_root: Path, previous_repo: TaskRepo, tmp_path: Path,
):
    first_release = previous_repo.get_manifest()
    initial_version = first_release.get_task(task.id)
    assert initial_version.revision == 1

    unchanged_release = ReleaseManifest.build([task], "bench-v5", previous_repo)
    unchanged_version = unchanged_release.get_task(task.id)
    assert unchanged_version == initial_version
    unchanged_repo = snapshot_release(task_root, tmp_path / "unchanged-release", unchanged_release)

    task.target_file.write_text(task.target_file.read_text() + "\n# revised gold\n")
    added_directory = task_root / "owner_repo/42/e1"
    shutil.copytree(task.id.dir, added_directory)
    tasks = TaskRepo(task_root).tasks
    changed_release = ReleaseManifest.build(tasks, "bench-v6", unchanged_repo)
    repeated_release = ReleaseManifest.build(tasks, "bench-v6", unchanged_repo)
    changed_version = changed_release.get_task(task.id)
    added_version = changed_release.get_task("owner_repo/42/e1")

    assert changed_version.revision == 2
    assert task.content_hash() != unchanged_repo.get_task(str(task.id)).content_hash()
    assert added_version.revision == 1
    assert repeated_release.model_dump() == changed_release.model_dump()


def test_manifest_stores_only_release_and_task_revisions(task: Task, task_root: Path, tmp_path: Path):
    original_metadata = task.metadata.model_dump(exclude_unset=True)
    original_metadata_bytes = task.id.metadata_file.read_bytes()
    manifest = TaskRepo(task_root).create_manifest("bench-v4", None)
    manifest_path = tmp_path / "manifest.json"

    manifest.write(manifest_path)

    assert json.loads(manifest_path.read_text()) == {
        "manifest_format": 1,
        "version": "bench-v4",
        "entries": [{"entry_id": "owner_repo/42/e0", "revision": 1}],
    }
    assert task.metadata.model_dump(exclude_unset=True) == original_metadata
    assert task.id.metadata_file.read_bytes() == original_metadata_bytes
    assert not {"revision", "content_hash", "added_in", "revised_in"}.intersection(Task.load(task.id).metadata.model_dump(exclude_unset=True))


def test_repo_manifest_is_sorted_and_repeatable(task: Task, task_root: Path, tmp_path: Path):
    for task_index in (2, 10):
        shutil.copytree(task.id.dir, task_root / f"owner_repo/42/e{task_index}")
    task_repo = TaskRepo(task_root)
    manifest = task_repo.create_manifest("bench-v4", None)
    manifest_from_reversed_tasks = ReleaseManifest.build(
        reversed(task_repo.tasks), "bench-v4", None
    )
    manifest_path = tmp_path / "manifest.json"
    manifest.write(manifest_path)
    initial_bytes = manifest_path.read_bytes()
    manifest_from_reversed_tasks.write(manifest_path)

    assert [entry.entry_id for entry in manifest.entries] == sorted(str(task.id) for task in task_repo.tasks)
    assert manifest_path.read_bytes() == initial_bytes
    assert ReleaseManifest.read(manifest_path).model_dump() == manifest.model_dump()


def test_same_release_regeneration_is_idempotent(task: Task, previous_repo: TaskRepo):
    repeated = ReleaseManifest.build([task], "bench-v4", previous_repo)

    assert repeated.model_dump() == previous_repo.get_manifest().model_dump()


@pytest.mark.parametrize("change_kind", ["code", "identity_metadata", "addition", "removal"])
def test_same_release_rejects_content_changes(
    task: Task, task_root: Path, previous_repo: TaskRepo, change_kind: str,
):
    if change_kind == "code":
        task.source_file.write_text(task.source_file.read_text() + "\n# changed source\n")
    elif change_kind == "identity_metadata":
        metadata = task.metadata.model_dump(exclude_unset=True)
        metadata["architecture"] = "sm90+"
        task.id.metadata_file.write_text(yaml.safe_dump(metadata))
    elif change_kind == "addition":
        shutil.copytree(task.id.dir, task_root / "owner_repo/42/e1")
    else:
        shutil.rmtree(task.id.dir)

    with pytest.raises(ValueError):
        ReleaseManifest.build(TaskRepo(task_root).tasks, "bench-v4", previous_repo)


def test_manifest_rejects_duplicate_ids_and_dropped_history(task: Task, previous_repo: TaskRepo):
    with pytest.raises(ValueError):
        ReleaseManifest.build([task, task], "bench-v4", None)
    with pytest.raises(ValueError):
        ReleaseManifest.build([], "bench-v5", previous_repo)
    with pytest.raises(ValueError):
        previous_repo.get_manifest().get_task("owner_repo/42/e1")


@pytest.mark.parametrize("revision", [0, -1, True, "1", 1.0, None])
def test_release_task_requires_positive_integer_revision(revision):
    with pytest.raises(ValueError):
        ReleaseTask(entry_id="owner_repo/42/e0", revision=revision)


@pytest.mark.parametrize("missing_field", ["entry_id", "revision"])
def test_release_task_requires_id_and_revision(missing_field: str):
    version_fields = {"entry_id": "owner_repo/42/e0", "revision": 1}
    del version_fields[missing_field]

    with pytest.raises(ValueError):
        ReleaseTask(**version_fields)


def test_release_task_requires_nonempty_id():
    with pytest.raises(ValueError):
        ReleaseTask(entry_id="", revision=1)


@pytest.mark.parametrize("manifest_text", [
    "{", "[]", '{"version": "bench-v3", "entries": []}',
    '{"manifest_format": 2, "version": "bench-v4", "entries": []}',
    '{"manifest_format": true, "version": "bench-v4", "entries": []}',
    '{"manifest_format": 1, "version": "", "entries": []}',
    '{"manifest_format": 1, "version": "bench-v4", "entries": [{"entry_id": "owner_repo/42/e0"}]}',
])
def test_manifest_read_rejects_malformed_or_unversioned_data(tmp_path: Path, manifest_text: str):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest_text)

    with pytest.raises(ValueError):
        ReleaseManifest.read(manifest_path)


def test_manifest_read_rejects_duplicate_entries(task: Task, tmp_path: Path):
    manifest = ReleaseManifest.build([task], "bench-v4", None)
    manifest_payload = manifest.model_dump()
    manifest_payload["entries"].append(dict(manifest_payload["entries"][0]))
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload))

    with pytest.raises(ValueError):
        ReleaseManifest.read(manifest_path)


@pytest.mark.parametrize("extra_field", ["content_hash", "added_in", "revised_in"])
def test_manifest_read_rejects_derived_task_fields(task: Task, tmp_path: Path, extra_field: str):
    manifest_payload = ReleaseManifest.build([task], "bench-v4", None).model_dump()
    manifest_payload["entries"][0][extra_field] = "derived value"
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload))

    with pytest.raises(ValueError):
        ReleaseManifest.read(manifest_path)


def test_get_manifest_reads_standard_release_path(previous_repo: TaskRepo):
    manifest = previous_repo.get_manifest()

    assert manifest.version == "bench-v4"
    assert manifest.get_task("owner_repo/42/e0").revision == 1


def test_get_manifest_requires_recorded_release(task_root: Path):
    with pytest.raises(FileNotFoundError):
        TaskRepo(task_root).get_manifest()


@pytest.mark.parametrize("roster_change", ["missing_task", "unlisted_task"])
def test_previous_release_roster_must_match_its_task_files(
    task: Task, previous_repo: TaskRepo, roster_change: str,
):
    previous_task_directory = previous_repo.get_task("owner_repo/42/e0").id.dir
    if roster_change == "missing_task":
        shutil.rmtree(previous_task_directory)
    else:
        shutil.copytree(previous_task_directory, previous_repo.path / "owner_repo/42/e1")
    invalid_previous_repo = TaskRepo(previous_repo.path)

    with pytest.raises(ValueError, match="does not match"):
        invalid_previous_repo.get_manifest()
    with pytest.raises(ValueError, match="does not match"):
        ReleaseManifest.build([task], "bench-v5", invalid_previous_repo)


def test_changelog_records_initial_revisions(task: Task, tmp_path: Path):
    manifest = ReleaseManifest.build([task], "bench-v4", None)
    changelog_path = tmp_path / "CHANGELOG.md"

    manifest.write_changelog(changelog_path, None)

    changelog = changelog_path.read_text()
    assert "## bench-v4" in changelog.splitlines()
    assert "| owner_repo/42/e0 | 1 |" in changelog.splitlines()
    assert "content_hash" not in changelog
    assert "added_in" not in changelog
    assert "revised_in" not in changelog


def test_changelog_render_is_read_only(task: Task, tmp_path: Path):
    manifest = ReleaseManifest.build([task], "bench-v4", None)
    changelog_path = tmp_path / "CHANGELOG.md"

    changelog = manifest.changelog_content(changelog_path, None)

    assert "## bench-v4" in changelog.splitlines()
    assert "| owner_repo/42/e0 | 1 |" in changelog.splitlines()
    assert not changelog_path.exists()


def test_changelog_appends_only_added_and_revised_tasks(task: Task, task_root: Path, tmp_path: Path):
    shutil.copytree(task.id.dir, task_root / "owner_repo/42/e1")
    previous_manifest = TaskRepo(task_root).create_manifest("bench-v4", None)
    previous_release = snapshot_release(task_root, tmp_path / "prior-release", previous_manifest)
    changelog_path = tmp_path / "CHANGELOG.md"
    previous_manifest.write_changelog(changelog_path, None)
    original_changelog = changelog_path.read_text()
    task.target_file.write_text(task.target_file.read_text() + "\n# revised gold\n")
    shutil.copytree(task.id.dir, task_root / "owner_repo/42/e2")
    next_manifest = TaskRepo(task_root).create_manifest("bench-v5", previous_release)

    next_manifest.write_changelog(changelog_path, previous_manifest)

    changelog = changelog_path.read_text()
    assert changelog.startswith(original_changelog)
    next_section = changelog.split("## bench-v5\n", 1)[1]
    assert "| owner_repo/42/e0 | 2 |" in next_section.splitlines()
    assert "| owner_repo/42/e2 | 1 |" in next_section.splitlines()
    assert "owner_repo/42/e1" not in next_section
    assert next_section.index("owner_repo/42/e0") < next_section.index("owner_repo/42/e2")


def test_changelog_marks_release_with_unchanged_tasks(task: Task, previous_repo: TaskRepo, tmp_path: Path):
    previous_manifest = previous_repo.get_manifest()
    changelog_path = tmp_path / "CHANGELOG.md"
    previous_manifest.write_changelog(changelog_path, None)
    next_manifest = ReleaseManifest.build([task], "bench-v5", previous_repo)

    next_manifest.write_changelog(changelog_path, previous_manifest)

    changelog = changelog_path.read_text()
    assert "No task revisions changed." in changelog.split("## bench-v5\n", 1)[1]
    assert changelog.count("owner_repo/42/e0") == 1


def test_changelog_same_release_regeneration_is_idempotent(task: Task, previous_repo: TaskRepo, tmp_path: Path):
    previous_manifest = previous_repo.get_manifest()
    changelog_path = tmp_path / "CHANGELOG.md"
    previous_manifest.write_changelog(changelog_path, None)
    original_changelog = changelog_path.read_bytes()
    repeated_manifest = ReleaseManifest.build([task], "bench-v4", previous_repo)

    repeated_manifest.write_changelog(changelog_path, previous_manifest)

    assert changelog_path.read_bytes() == original_changelog


def test_changelog_same_release_requires_recorded_heading(task: Task, tmp_path: Path):
    manifest = ReleaseManifest.build([task], "bench-v4", None)
    changelog_path = tmp_path / "CHANGELOG.md"

    with pytest.raises(ValueError, match="Previous release is missing"):
        manifest.write_changelog(changelog_path, manifest)

    assert not changelog_path.exists()


@pytest.mark.parametrize("existing_content", [None, "", "# Release changelog\n"])
def test_changelog_requires_previous_history_before_appending(
    task: Task, previous_repo: TaskRepo, tmp_path: Path, existing_content: str | None,
):
    previous_manifest = previous_repo.get_manifest()
    next_manifest = ReleaseManifest.build([task], "bench-v5", previous_repo)
    changelog_path = tmp_path / "CHANGELOG.md"
    if existing_content is not None:
        changelog_path.write_text(existing_content)

    with pytest.raises(ValueError, match="Previous release is missing"):
        next_manifest.write_changelog(changelog_path, previous_manifest)

    if existing_content is None:
        assert not changelog_path.exists()
    else:
        assert changelog_path.read_text() == existing_content


def test_changelog_rejects_conflicting_same_release(task: Task, tmp_path: Path):
    previous_manifest = ReleaseManifest.build([task], "bench-v4", None)
    changelog_path = tmp_path / "CHANGELOG.md"
    previous_manifest.write_changelog(changelog_path, None)
    original_changelog = changelog_path.read_bytes()
    conflicting_manifest = ReleaseManifest.model_validate({
        "manifest_format": 1,
        "version": "bench-v4",
        "entries": [{"entry_id": "owner_repo/42/e0", "revision": 2}],
    })

    with pytest.raises(ValueError, match="already recorded release"):
        conflicting_manifest.write_changelog(changelog_path, previous_manifest)

    assert changelog_path.read_bytes() == original_changelog


def test_changelog_rejects_duplicate_release_heading(task: Task, tmp_path: Path):
    manifest = ReleaseManifest.build([task], "bench-v4", None)
    changelog_path = tmp_path / "CHANGELOG.md"
    manifest.write_changelog(changelog_path, None)
    original_changelog = changelog_path.read_bytes()

    with pytest.raises(ValueError, match="already recorded"):
        manifest.write_changelog(changelog_path, None)

    assert changelog_path.read_bytes() == original_changelog


def test_manifest_generation_imports_only_cpu_metadata_dependencies(
    task_root: Path, previous_repo: TaskRepo, tmp_path: Path,
):
    source_root = Path(__file__).parents[1] / "src"
    check_script = r'''
import importlib.abc
import sys

class BlockRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = (
            "torch", "triton", "cupy", "swe_kernel_bench_harness",
        )
        if any(fullname == prefix or fullname.startswith(prefix + ".") for prefix in blocked):
            raise AssertionError("Unexpected runtime import: " + fullname)

sys.meta_path.insert(0, BlockRuntimeImports())
sys.path.insert(0, sys.argv[1])
from swe_kernel_bench import TaskRepo
from swe_kernel_bench.release_manifest import ReleaseManifest

task_repo = TaskRepo(sys.argv[2])
previous_repo = TaskRepo(sys.argv[4])
assert previous_repo.get_manifest().version == "bench-v4"
manifest = task_repo.create_manifest("bench-v5", previous_repo)
manifest.write(sys.argv[3])
loaded_manifest = ReleaseManifest.read(sys.argv[3])
assert loaded_manifest.get_task(task_repo.tasks[0].id).revision == 1
'''
    completed = subprocess.run(
        [sys.executable, "-I", "-c", check_script, str(source_root), str(task_root),
         str(tmp_path / "manifest.json"), str(previous_repo.path)],
        text=True, capture_output=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
