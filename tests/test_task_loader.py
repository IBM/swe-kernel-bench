"""Task loading reuses registry identity and metadata without importing executable task code."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

from swe_kernel_bench import Task, TaskRepo
from swe_kernel_bench.entries import TaskID, list_entries
from swe_kernel_bench.task_metadata import TaskMetadata
from swe_kernel_bench.schema import TASK_FILES


@pytest.fixture
def task_root(tmp_path: Path) -> Path:
    entry_directory = tmp_path / "owner_repo" / "42" / "e0"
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
        "additional_task_note": "preserved",
    }
    for filename in TASK_FILES:
        if filename == "metadata.yaml":
            (entry_directory / filename).write_text(yaml.safe_dump(metadata))
        else:
            (entry_directory / filename).write_text("raise AssertionError('task code was imported')\n")
    return tmp_path


@pytest.fixture
def recorded_task(task_root: Path) -> Task:
    task = TaskRepo(task_root).get_task("owner_repo/42/e0")
    result_file = task.id.target_result_file
    result_file.parent.mkdir()
    result_file.write_text(json.dumps({
        "entry": str(task.id), "impl": "target", "runs": [
            {"status": "success", "workloads": [{
                "workload": "small", "source_baseline_ms": {"direct": 8.0},
                "target_ms": 2.0, "passed": True,
            }]},
            {"status": "error", "error": "Measurement failed", "workloads": []},
        ],
    }))
    return task


def test_task_evaluation_preserves_recorded_history(recorded_task: Task):
    result_file = recorded_task.id.target_result_file
    original_content = result_file.read_bytes()

    evaluation = recorded_task.get_evaluation()

    assert evaluation.model_dump(exclude_unset=True) == json.loads(original_content)
    assert evaluation.latest().succeeded is False
    assert result_file.read_bytes() == original_content


def test_task_without_evaluation_reports_missing_reference(task_root: Path):
    task = TaskRepo(task_root).get_task("owner_repo/42/e0")
    with pytest.raises(FileNotFoundError, match="target.json"):
        task.get_evaluation()


def test_repo_preserves_metadata_paths_and_files(task_root: Path):
    original_contents = {path: path.read_bytes() for path in task_root.rglob("*") if path.is_file()}
    task_repo = TaskRepo(task_root)
    task = task_repo.get_task("owner_repo/42/e0")

    assert task_repo.path == task_root
    assert task_repo.tasks == (task,)
    assert task_repo.tasks[0] is task
    assert isinstance(task, Task)
    assert isinstance(task.metadata, TaskMetadata)
    assert task.id == "owner_repo/42/e0"
    assert task.id.dir == task_root / "owner_repo" / "42" / "e0"
    assert task.metadata.task_format == 1
    assert task.metadata.additional_task_note == "preserved"
    assert task.source_file == task.id.dir / "source.py"
    assert task.target_file == task.id.dir / "target.py"
    assert task.infra_file == task.id.dir / "infra.py"
    assert {path: path.read_bytes() for path in original_contents} == original_contents


def test_typed_metadata_preserves_extensions_and_nested_scope(task_root: Path):
    entry_id = TaskID("owner_repo/42/e0", task_root)
    metadata = yaml.safe_load(entry_id.metadata_file.read_text())
    metadata["additional_data"] = {"labels": ["one", "two"]}
    metadata["focus"] = {
        "target": "row reduction", "source_baseline": "separate operations",
        "exclusions": [], "additional_scope": "preserved",
    }
    entry_id.metadata_file.write_text(yaml.safe_dump(metadata))
    original_bytes = entry_id.metadata_file.read_bytes()

    task = Task.load(entry_id)

    assert task.metadata.focus.target == "row reduction"
    assert task.metadata.focus.additional_scope == "preserved"
    assert task.metadata.additional_data == {"labels": ["one", "two"]}
    assert task.metadata.model_dump(exclude_unset=True) == {**metadata, "task_format": 1}
    assert entry_id.metadata_file.read_bytes() == original_bytes


def test_discovery_reuses_registry_order_and_supersession(task_root: Path):
    legacy_directory = task_root / "owner_repo" / "42_0"
    legacy_directory.mkdir()
    (legacy_directory / "__init__.py").write_text("")
    for variant_number in (10, 2):
        entry_directory = task_root / "owner_repo" / "42" / f"e{variant_number}"
        shutil.copytree(task_root / "owner_repo/42/e0", entry_directory)

    task_repo = TaskRepo(task_root)
    task_ids = [task.id for task in task_repo.tasks]
    assert task_ids == list_entries(task_root)
    assert task_ids == ["owner_repo/42/e0", "owner_repo/42/e2", "owner_repo/42/e10"]


def test_loader_uses_the_supplied_root_for_an_entry_id(task_root: Path, tmp_path: Path):
    foreign_identifier = TaskID("owner_repo/42/e0", tmp_path / "other_tree")
    assert TaskRepo(task_root).get_task(foreign_identifier).id.dir == task_root / "owner_repo/42/e0"


def test_repo_retains_tasks_after_the_tree_changes(task_root: Path):
    task_repo = TaskRepo(task_root)
    task = task_repo.get_task("owner_repo/42/e0")
    shutil.copytree(task.id.dir, task_root / "owner_repo/42/e1")
    task.id.metadata_file.write_text("name: [\n")

    assert task_repo.get_task(task.id) is task
    assert task.metadata.name == "row_sum"
    assert [task.id for task in task_repo.tasks] == ["owner_repo/42/e0"]
    with pytest.raises(ValueError, match="Unknown task"):
        task_repo.get_task("owner_repo/42/e1")


def test_repo_validates_every_discovered_task(task_root: Path):
    incomplete_directory = task_root / "owner_repo/42/e1"
    incomplete_directory.mkdir()
    (incomplete_directory / "__init__.py").write_text("")

    with pytest.raises(FileNotFoundError, match="owner_repo/42/e1"):
        TaskRepo(task_root)


@pytest.mark.parametrize("task_id", ["owner_repo/42", "../owner_repo/42/e0", "/owner_repo/42/e0", "unknown_repo/1/e0"])
def test_unknown_ids_are_rejected(task_root: Path, task_id: str):
    task_repo = TaskRepo(task_root)
    with pytest.raises(ValueError, match="Unknown task"):
        task_repo.get_task(task_id)


@pytest.mark.parametrize("filename", ["metadata.yaml", "source.py", "target.py", "infra.py"])
def test_missing_task_files_are_reported(task_root: Path, filename: str):
    (task_root / "owner_repo/42/e0" / filename).unlink()
    with pytest.raises(FileNotFoundError, match=filename):
        TaskRepo(task_root)


def test_task_files_must_be_regular_files(task_root: Path):
    source_path = task_root / "owner_repo/42/e0/source.py"
    source_path.unlink()
    source_path.mkdir()
    with pytest.raises(FileNotFoundError, match="source.py"):
        TaskRepo(task_root)


def test_missing_package_marker_makes_task_undiscoverable(task_root: Path):
    (task_root / "owner_repo/42/e0/__init__.py").unlink()
    task_repo = TaskRepo(task_root)
    assert task_repo.tasks == ()
    with pytest.raises(ValueError, match="Unknown task"):
        task_repo.get_task("owner_repo/42/e0")


@pytest.mark.parametrize("metadata_text", ["- item\n", "scalar\n", "name: [\n"])
def test_invalid_yaml_metadata_is_reported_as_value_error(task_root: Path, metadata_text: str):
    (task_root / "owner_repo/42/e0/metadata.yaml").write_text(metadata_text)
    with pytest.raises(ValueError, match="invalid metadata"):
        TaskRepo(task_root)


@pytest.mark.parametrize("task_format", [2, "1", True, None])
def test_unsupported_task_formats_are_rejected(task_root: Path, task_format):
    metadata_path = task_root / "owner_repo/42/e0/metadata.yaml"
    metadata = yaml.safe_load(metadata_path.read_text())
    metadata["task_format"] = task_format
    metadata_path.write_text(yaml.safe_dump(metadata))
    with pytest.raises(ValueError, match="task_format"):
        TaskRepo(task_root)


def test_root_errors_are_reported(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Task root"):
        TaskRepo(tmp_path / "missing")
    root_file = tmp_path / "root_file"
    root_file.write_text("")
    with pytest.raises(NotADirectoryError, match="Task root"):
        TaskRepo(root_file)


def test_loader_imports_only_cpu_metadata_dependencies(task_root: Path, recorded_task: Task):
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

task_repo = TaskRepo(sys.argv[2])
task = task_repo.tasks[0]
assert task.metadata.task_format == 1
assert task.source_file.is_file()
assert task.target_file.is_file()
assert task.infra_file.is_file()
evaluation = task.get_evaluation()
assert evaluation.entry == str(task.id)
assert evaluation.runs[0].workloads[0].target_ms == 2.0
assert evaluation.latest().succeeded is False
'''
    completed = subprocess.run(
        [sys.executable, "-I", "-c", check_script, str(source_root), str(task_root)],
        text=True, capture_output=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
