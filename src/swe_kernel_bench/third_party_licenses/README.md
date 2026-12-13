# Upstream licenses and attribution

This directory contains the applicable upstream LICENSE and NOTICE texts for
code distributed in the benchmark tasks. It is shared across tasks and lives
beside [`entries/`](../entries/).

In the source distribution, the package-level [LICENSE](../../../LICENSE) and
[LICENSE-DATA](../../../LICENSE-DATA) remain at the package root.
Installed wheels retain these documents under the distribution's
`.dist-info/licenses/` directory.
Upstream task code retains its own terms; the package software and data licenses
do not replace them.

## Find the terms for a task

1. Read the copyright and license notices retained in the task's source, target
   and helper files.
2. Find its repository record through the root
   [ATTRIBUTION.md](../../../ATTRIBUTION.md). Each record identifies the tasks
   it covers and links to the applicable shared legal texts.
3. Follow those links, including any additional terms for embedded upstream code.

Each repository directory uses `LICENSE` for its main terms, `NOTICE` where
required, and `licenses/` for distinct additional terms. Identical complete
license texts can be shared; repository attribution records retain the required
project credits and applicability.

The package's license expression includes `LicenseRef-Upstream-Task-Code` to
identify these per-file upstream terms. The wheel and source distribution include
the legal texts, attribution records and this guide.
