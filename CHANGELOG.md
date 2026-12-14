# Changelog

Notable changes to the project are recorded here.

## Unreleased

## 0.1.1 - 2026-12-14

- Published task release `bench-v5` with the same 160 tasks and task revisions.
- Retained only each workload's paper-selected source baseline and matching
  statistics and samples, preserving gold measurements and paper speedups.
- Documented the distinction between original admission measurements and the
  13 paper reference gold speedups below 1×.

## 0.1.0

- Added the task-loader package and the `bench-v4` release of 160 tasks,
  including metadata, source and target implementations, workload definitions,
  and reference results.
- Added the reference timing reader, package CPU tests, and Travis configuration.
- Added package licenses, shared upstream license texts, and repository attribution.

Task revisions are recorded in the [release changelog](src/swe_kernel_bench/entries/CHANGELOG.md)
and [manifest](src/swe_kernel_bench/entries/manifest.json).

### Changed

- Replaced repository-template documentation with project information and
  contribution guidance.
- Identified the project maintainer and private reporting contacts.
- Documented the software, benchmark-data, and upstream task licensing scopes.
- Removed the unrelated Ruby/Travis CI example.
