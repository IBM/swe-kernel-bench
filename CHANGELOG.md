# Changelog

Notable changes to the project are recorded here.

## Unreleased

- Run the CPU test suite on pull requests and pushes to `main` with GitHub Actions.

## 0.1.1 - 2026-12-14

- Published package `0.1.1` with 160 tasks and their recorded revisions.
- Retained only each workload's paper-selected source baseline and matching
  statistics and samples, preserving gold measurements and paper speedups.
- Documented the distinction between original admission measurements and the
  13 paper reference gold speedups below 1×.

- Included the task-loader package and 160 tasks,
  including metadata, source and target implementations, workload definitions,
  and reference results.
- Included the reference timing reader and package CPU tests.
- Included package licenses, shared upstream license texts, and repository attribution.

Task revisions are recorded in the [release changelog](src/swe_kernel_bench/entries/CHANGELOG.md)
and [manifest](src/swe_kernel_bench/entries/manifest.json).
