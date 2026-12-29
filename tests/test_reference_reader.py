"""Reference reading preserves evidence without loading execution or analysis code."""

import json
import subprocess
import sys

import pytest
from pydantic import ValidationError

from swe_kernel_bench import TaskEvaluation


def reference_record() -> dict:
    return {
        "entry": "owner_repo/42/e0", "impl": "target", "runs": [{
            "status": "success", "timestamp": "2026-12-09T10:00:00+00:00",
            "infra_fingerprint": "0123456789abcdef",
            "metadata": {"gpu": "NVIDIA H100", "mode": "full",
                         "environment": {"python": "3.11", "torch": "2.8", "cuda": "12.8"}},
            "workloads": [{
                "workload": "verified", "passed": True, "target_ms": 2.0,
                "source_baseline_ms": {"direct": 8.0, "compile_default": 6.0},
                "target_stats": {"median": 2.0, "num_iters": 2, "times": [1.9, 2.1]},
                "n_correctness_trials": 10, "atol": 1e-5, "rtol": 1e-4,
            }],
        }],
    }


def test_reader_imports_and_reads_without_execution_packages(tmp_path):
    result_path = tmp_path / "target.json"
    result_path.write_text(json.dumps(reference_record()))
    script = '''
import importlib.abc
import importlib.util
import sys

class BlockExecutionImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("swe_kernel_bench_harness", "kernel_discovery_bench", "torch", "numpy")):
            raise AssertionError("Reference reader imported " + fullname)

sys.meta_path.insert(0, BlockExecutionImports())
from swe_kernel_bench import TaskEvaluation
from swe_kernel_bench.task_evaluation import SoloRun, SoloWorkload
result = TaskEvaluation.load(sys.argv[1])
run = result.latest()
assert type(run) is SoloRun
assert type(run.workloads[0]) is SoloWorkload
assert run.metadata["gpu"] == "NVIDIA H100"
assert run.infra_fingerprint == "0123456789abcdef"
assert run.workloads[0].source_baseline_ms == {"direct": 8.0, "compile_default": 6.0}
assert run.workloads[0].target_stats.times == [1.9, 2.1]
assert run.workloads[0].correct is True
assert importlib.util.find_spec("swe_kernel_bench.benchmark_result") is None
assert importlib.util.find_spec("swe_kernel_bench.result_policy") is None
'''
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(result_path)], capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_reader_preserves_reference_records_without_changing_the_file(tmp_path):
    record = reference_record()
    record["archive_provenance"] = {"revision": "recorded"}
    run_record = record["runs"][0]
    run_record["run_diagnostics"] = {"events": [1, 2]}
    workload_record = run_record["workloads"][0]
    workload_record["workload_diagnostics"] = {"launch": "recorded"}
    statistics = workload_record["target_stats"]
    statistics["timing_diagnostics"] = {"stream": "recorded"}
    statistics["memory"] = {
        "max_peak_mb": 12.0, "allocator_diagnostics": [1, None],
    }
    result_path = tmp_path / "target.json"
    content = json.dumps(record).encode()
    result_path.write_bytes(content)

    result = TaskEvaluation.load(result_path)
    run = result.latest()

    assert result.entry == "owner_repo/42/e0"
    assert run.metadata["environment"]["cuda"] == "12.8"
    assert run.workloads[0].target_ms == 2.0
    assert run.workloads[0].n_correctness_trials == 10
    assert run.workloads[0].atol == 1e-5
    assert result_path.read_bytes() == content
    assert TaskEvaluation.from_json_bytes(content) == result
    assert result.model_dump(exclude_unset=True) == record


@pytest.mark.parametrize("verdict", [None, False, True])
def test_recorded_verdict_is_independent_of_execution_outcome(verdict):
    record = reference_record()
    record["runs"][0]["workloads"][0].update(passed=verdict, source_outcome="oom", target_outcome="faulted")
    result = TaskEvaluation.from_json_bytes(json.dumps(record).encode())
    assert result.latest().workloads[0].correct is verdict


def test_paired_solution_results_are_outside_the_reference_reader():
    record = reference_record()
    record["impl"] = "solution"
    with pytest.raises(ValidationError):
        TaskEvaluation.from_json_bytes(json.dumps(record).encode())


def test_latest_run_keeps_its_recorded_failure_status():
    record = reference_record()
    record["runs"].append({"status": "error", "error": "Measurement failed", "workloads": []})
    result = TaskEvaluation.from_json_bytes(json.dumps(record).encode())
    assert result.latest().succeeded is False


def test_empty_reference_has_no_latest_run():
    assert TaskEvaluation(entry="owner_repo/42/e0", impl="target").latest() is None


def test_latest_selects_recorded_device():
    """GPU filtering must preserve recorded failures and unfiltered H100 access."""
    record = reference_record()
    h100_run = record["runs"][0]
    record["runs"] = [
        {**h100_run, "metadata": {"gpu": "NVIDIA A100"}},
        {**h100_run, "metadata": {"gpu": "NVIDIA A100"}, "status": "error"},
        h100_run,
    ]
    evaluation = TaskEvaluation.model_validate(record)

    assert evaluation.latest().gpu == "NVIDIA H100"
    assert evaluation.latest("NVIDIA A100").succeeded is False
    assert evaluation.latest("NVIDIA H100") == evaluation.latest()
    assert evaluation.latest("NVIDIA B200") is None


@pytest.mark.parametrize("statistics", [
    {"median": "2.0"},
    {"median": float("nan")},
    {"memory": {"max_peak_mb": float("inf")}},
])
def test_preserving_diagnostics_keeps_numeric_validation(statistics):
    record = reference_record()
    record["runs"][0]["workloads"][0]["target_stats"] = statistics

    with pytest.raises(ValidationError):
        TaskEvaluation.from_json_bytes(json.dumps(record).encode())
