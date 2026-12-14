# swe-kernel-bench

SWE-KERNEL-BENCH contains 160 GPU kernel optimization tasks derived from
real-world open-source pull requests, together with their reference timings.
The embedded task release is `bench-v5`.
See the [release notes](docs/release_notes.md) for the accepted reference limitations.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
these commands from this package directory (the directory containing this README
and `pyproject.toml`):

```bash
uv venv
uv pip install .
uv run --no-project python
```

This creates a local `.venv`, installs the package and its dependencies, and opens
Python. `--no-project` uses that environment without syncing an enclosing uv
workspace. In Python:

```python
from swe_kernel_bench import TaskRepo
from swe_kernel_bench.entries import ENTRIES_DIR

task_repo = TaskRepo(ENTRIES_DIR)
task = task_repo.tasks[0]
print(task.metadata.name)
```

`task_repo.tasks` is an ordered tuple of `Task` objects. Each task carries its ID
in `task.id`; iterate over the collection or use `task_repo.get_task(task_id)`
when you already know an ID.

The package includes the published task release. Pass another directory to load a task repository
using the same format.

## Reference timings

Read the saved source-versus-target measurements included with a task:

```python
evaluation = task.get_evaluation()
run = evaluation.latest()
if run is not None:
    print(run.metadata, run.infra_fingerprint)
    for workload in run.workloads:
        print(workload.workload, workload.source_baseline_ms, workload.target_ms, workload.correct)
```

`task.get_evaluation()` returns a `TaskEvaluation` containing source and target
timings, correctness verdicts, timing statistics and measurement provenance.
Each workload includes only the source baseline used for paper scoring: default
`torch.compile` for PyTorch sources, with the direct timing as fallback when
compilation has no timing; other sources use the direct timing. The baseline keeps
its recorded name (`direct` or `eager` for an uncompiled source) and matching
statistics, including timing samples. Target measurements are retained unchanged.

Use `TaskEvaluation.load(path)` to read a reference file directly. Speedup analysis,
solution results and result recording belong to the harness.

The reference measurements reproduce the paper's gold-speedup statistics for all
160 tasks. Tasks were selected using earlier measurements that satisfied the
admission threshold of 1×. Thirteen tasks have gold speedups below 1× in the later
reference measurements used by the paper; they remain included to preserve its
160-task cohort.

## Tests

From this package directory, after installing the package and its dependencies:

```bash
uv pip install pytest numpy torch
uv run --no-project python -m pytest --tb=short
```

The tests use synthetic tasks and CPU tensors. `.travis.yml` installs the package,
pytest, NumPy, and CPU PyTorch, then runs this suite on Python 3.11.

## Licensing and attribution

The distribution contains software, benchmark data and upstream task code with
different licensing scopes:

- IBM-authored software is licensed under [Apache-2.0](LICENSE).
- IBM-authored metadata, manifests, reference results and the task format
  specification are licensed under [CC BY 4.0](LICENSE-DATA).
- Task implementation and helper code retains its applicable upstream licenses,
  including copyright notices and required credits.

See [Upstream licenses and attribution](src/swe_kernel_bench/third_party_licenses/README.md)
for the legal-file layout and how to find the terms for a task.
[ATTRIBUTION.md](ATTRIBUTION.md) indexes the repository attribution records.

## Contributing

Use the [issue tracker](https://github.com/IBM/swe-kernel-bench/issues) for bug
reports and feature proposals. See [CONTRIBUTING.md](CONTRIBUTING.md) for the
contribution process and DCO sign-off requirements.

The project is maintained by [@matanor](https://github.com/matanor). See
[MAINTAINERS.md](MAINTAINERS.md) for contact information,
[SECURITY.md](SECURITY.md) for private vulnerability reporting, and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community expectations.
