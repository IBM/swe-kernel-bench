# swe-kernel-bench

SWE-KERNEL-BENCH contains 160 GPU kernel optimization tasks derived from
real-world open-source pull requests, together with their reference timings.
The package version is `0.1.2`.
See the [release notes](docs/release_notes.md) for the accepted reference limitations.

- [SWE-KERNEL-BENCH: A Live Benchmark for GPU Kernel Generation](https://arxiv.org/abs/2612.21630) describes the benchmark design and evaluation.
- The [benchmarking harness](https://github.com/IBM/swe-kernel-bench-harness) checks correctness and measures GPU performance locally.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then clone
the repository and open Python from its root:

```bash
git clone https://github.com/IBM/swe-kernel-bench.git
cd swe-kernel-bench
uv run python
```

`uv run` creates a local `.venv`, installs the package and its dependencies, and
opens Python. In Python:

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

The reader preserves undeclared diagnostic fields at every level of the recorded
history while validating declared measurement fields.

Use `TaskEvaluation.load(path)` to read a reference file directly. Speedup analysis,
solution results and result recording belong to the harness.

The reference measurements reproduce the paper's gold-speedup statistics for all
160 tasks. Tasks were selected using earlier measurements that satisfied the
admission threshold of 1×. Thirteen tasks have gold speedups below 1× in the later
reference measurements used by the paper; they remain included to preserve its
160-task cohort.

Individual studies are documented under [Experiments](docs/experiments/README.md).

## Tests

From the repository root:

```bash
uv run --with pytest --with numpy --with torch python -m pytest --tb=short
```

The tests use synthetic tasks and CPU tensors. `--with` supplies the test
dependencies for this command. [GitHub Actions](.github/workflows/tests.yml)
runs the same suite on every pull request and on pushes to `main`, using
Python 3.11 and CPU PyTorch. See [Contributing](CONTRIBUTING.md) for how to
verify a pull request's test run.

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
