"""A100 references use the study's protocol and preserve its fixed cohort."""

from swe_kernel_bench import TaskEvaluation, TaskRepo
from swe_kernel_bench.entries import ENTRIES_DIR
from swe_kernel_bench.task_evaluation import SoloRun


def paper_a100_selection_run(evaluation: TaskEvaluation) -> SoloRun | None:
    # Appendix C.11's fixed selection uses measurements dated 11 November 2026.
    return next((run for run in reversed(evaluation.runs)
                 if run.gpu == "NVIDIA A100-SXM4-80GB"
                 and run.timestamp is not None
                 and run.timestamp.startswith("2026-11-11T")
                 and run.infra_fingerprint == "d8fafe0a8a149158"), None)


def test_a100_references_cover_tasks_with_study_protocol_measurements():
    """Coverage must use a common protocol and preserve existing H100 references."""
    task_repo = TaskRepo(ENTRIES_DIR)
    compatible_tasks = [task for task in task_repo.tasks
                        if task.metadata.architecture in {"sm70+", "sm75+", "sm80+"}]
    compatible_task_ids = {task.id for task in compatible_tasks}
    assert len(compatible_tasks) == 119
    missing_reference_task_ids = {"vllm-project_vllm/3/e0"}
    selection_runs = []
    reference_count = 0
    for task in task_repo.tasks:
        evaluation = task.get_evaluation()
        a100_run = evaluation.latest("NVIDIA A100-SXM4-80GB")
        if task.id in compatible_task_ids and str(task.id) not in missing_reference_task_ids:
            assert a100_run is not None and a100_run.succeeded
            assert a100_run.workloads
            assert a100_run.infra_fingerprint == "d8fafe0a8a149158"
            reference_count += 1
        else:
            assert a100_run is None
        assert evaluation.latest().gpu == "NVIDIA H100 80GB HBM3"
        selection_run = paper_a100_selection_run(evaluation)
        if selection_run is not None:
            selection_runs.append(selection_run)
    assert len(selection_runs) == 117
    assert reference_count == 118


def test_non_selection_a100_reference_is_excluded_from_paper_cohort():
    """Reference availability must not change the paper's fixed cohort."""
    task_repo = TaskRepo(ENTRIES_DIR)
    evaluation = task_repo.get_task("NVIDIA_TensorRT-LLM/12642/e0").get_evaluation()
    assert evaluation.latest("NVIDIA A100-SXM4-80GB").timestamp.startswith("2026-11-12")
    assert paper_a100_selection_run(evaluation) is None


def test_unavailable_a100_reference_is_not_counted():
    """A missing measurement must not count as a valid reference."""
    task_repo = TaskRepo(ENTRIES_DIR)
    evaluation = task_repo.get_task("vllm-project_vllm/3/e0").get_evaluation()
    assert evaluation.latest("NVIDIA A100-SXM4-80GB") is None
