# Contributing

We welcome focused contributions to SWE-KERNEL-BENCH. Follow the installation
and CPU test instructions in [README.md](README.md) before opening a pull
request. [GitHub Actions](.github/workflows/tests.yml) runs the CPU test suite on
every pull request and on pushes to `main`, using Python 3.11 and CPU PyTorch.
Check that **CPU tests (Python 3.11)** passes for your pull request's latest commit.

## Proposing a change

Use the [issue tracker](https://github.com/IBM/swe-kernel-bench/issues) to report
bugs, suggest features, or discuss substantial changes before implementation.
For vulnerabilities, follow the private reporting process in
[SECURITY.md](SECURITY.md).

To contribute:

1. Fork the repository and create a branch for your change.
2. Keep the change focused and follow the existing code and documentation style.
3. Check affected documentation, links, and any applicable tests.
4. Sign off each commit as described below.
5. Open a [pull request](https://github.com/IBM/swe-kernel-bench/pulls) describing
   the problem, the change, and how you checked it. Link any related issue.

A maintainer reviews and approves changes before merge. See
[MAINTAINERS.md](MAINTAINERS.md) for the current maintainer.

## Developer Certificate of Origin

Each commit must include a sign-off confirming that the contributor accepts the
[Developer Certificate of Origin 1.1](https://developercertificate.org/).

Use `git commit -s` to add a sign-off with your configured name and email:

```text
Signed-off-by: Your Name <your.email@example.com>
```

## Licenses and attribution

Original project software follows the [Apache License 2.0](LICENSE).
IBM-authored benchmark metadata, release manifests, reference results, and the
task format specification use
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

Preserve existing copyright notices, licenses, and attribution when changing
or adding upstream-derived material. Task code retains its applicable upstream
licenses; do not replace those notices with a blanket Apache-2.0 header. Include
the source repository, revision, applicable licenses, and required attribution
for upstream-derived task contributions.

## Community and communication

Use GitHub issues and pull requests for project discussion. Follow the
[Code of Conduct](CODE_OF_CONDUCT.md), including its private reporting process
for conduct concerns.
