"""Task identities, file paths and repository discovery."""

import re
from pathlib import Path

ENTRIES_DIR = Path(__file__).parent
VARIANT_ENTRY_PATTERN = re.compile(r"^e(\d+)$")
SOLUTIONS_DIRNAME = "solutions"

def solutions_root(entry_dir: Path) -> Path:
    return Path(entry_dir) / SOLUTIONS_DIRNAME


def variant_dir(entry_dir: Path, slug: str) -> Path:
    return solutions_root(entry_dir) / slug


def impl_source_path(entry_dir: Path, impl: str, solution_variant: str | None = None) -> Path:
    """On-disk source file for an impl: `<entry>/<impl>.py`, or the variant's solution.py."""
    if impl == "solution":
        if solution_variant is None:
            raise ValueError("solution_variant is required for impl='solution'")
        return variant_dir(entry_dir, solution_variant) / "solution.py"
    return Path(entry_dir) / f"{impl}.py"


def impl_result_path(entry_dir: Path, impl: str, solution_variant: str | None = None) -> Path:
    """Benchmark result file for an impl: `<entry>/results/<impl>.json`, or the variant's result.json."""
    if impl == "solution":
        if solution_variant is None:
            raise ValueError("solution_variant is required for impl='solution'")
        return variant_dir(entry_dir, solution_variant) / "result.json"
    return Path(entry_dir) / "results" / f"{impl}.json"


class TaskID(str):
    """A task's identifier, directory, and artifact file paths.

    Subclasses `str` because the identifier is also a value that travels outside the process —
    it is serialized into every ``results/*.json`` as ``"entry"``, used as a dict key and a
    result key, and arrives from argparse as a bare string. A non-str wrapper would
    break equality, `in`, and dict lookup *silently* (returning False/None rather than raising),
    which is the failure mode this module exists to remove.

    The directory is carried alongside, so callers ask an entry where its files are instead of
    receiving a (name, dir) pair that nothing keeps consistent. Note the root is identity-neutral:
    equality and hashing are `str`'s, so two TaskIDs with the same id but different roots compare
    equal. Pass one where a tree matters, not the bare string.

    Not safe to hand to ``yaml.safe_dump`` (RepresenterError) or ``yaml.dump`` (emits a
    ``!!python/object`` tag) — call ``str()`` first when writing one into a YAML document.
    """

    __slots__ = ("_root",)

    def __new__(cls, task_id: str, root: Path | None = None) -> "TaskID":
        self = super().__new__(cls, task_id)
        if root is None:
            # Re-wrapping a TaskID keeps its tree; only a bare str defaults to the registry.
            # Otherwise TaskID(other) would silently repoint at ENTRIES_DIR and resolve to a
            # different entry with the same id.
            root = other_root if (other_root := getattr(task_id, "_root", None)) else ENTRIES_DIR
        self._root = Path(root)
        return self

    # --- identity ------------------------------------------------------------

    @property
    def repo_slug(self) -> str:
        """The `owner_repo` component (e.g. `linkedin_Liger-Kernel`)."""
        return self.split("/")[0]

    @property
    def pr_number(self) -> int:
        """The pull request this entry was extracted from.

        Reads the id rather than `metadata.yaml` so callers can group entries by PR without loading
        (and merging) metadata for each one. Answers the same for both layouts: the PR component is
        `672` in `repo/672/e0` and `672_0` in the legacy `repo/672_0`.
        """
        return int(_pr_component(self.split("/")[1]))

    @property
    def is_variant(self) -> bool:
        """Whether this is a three-level `e<index>` variant rather than a legacy flat entry.

        The layout question asked of the id alone, so no caller re-derives it from a segment count
        or its own copy of `VARIANT_ENTRY_PATTERN`. True for `repo/672/e0`, False for `repo/672_0`.
        """
        return VARIANT_ENTRY_PATTERN.match(self.split("/")[-1]) is not None

    @property
    def slug(self) -> str:
        """Flattened to a single path segment, for cluster job names and staging directories.

        Job names must be one segment with no separators; this is the only definition of that
        flattening, so a layout change cannot leave one call site spelling it differently.
        """
        return self.replace("/", "_")

    # --- the entry's own files -----------------------------------------------

    @property
    def dir(self) -> Path:
        return self._root / self

    @property
    def metadata_file(self) -> Path:
        return self.dir / "metadata.yaml"

    @property
    def init_file(self) -> Path:
        """The package marker that makes the entry importable, and that discovery keys off."""
        return self.dir / "__init__.py"

    def impl_file(self, impl: str, solution_variant: str | None = None) -> Path:
        """Source for one impl: `source.py`/`target.py`/`infra.py`, or a variant's solution.py."""
        return impl_source_path(self.dir, impl, solution_variant)

    def result_file(self, impl: str, solution_variant: str | None = None) -> Path:
        """Benchmark results for one impl: `results/<impl>.json`, or the variant's result.json."""
        return impl_result_path(self.dir, impl, solution_variant)

    @property
    def source_file(self) -> Path:
        return self.impl_file("source")

    @property
    def target_file(self) -> Path:
        return self.impl_file("target")

    @property
    def infra_file(self) -> Path:
        return self.dir / "infra.py"

    @property
    def target_result_file(self) -> Path:
        return self.result_file("target")

    # --- solution variants ---------------------------------------------------

    def variant_dir(self, slug: str) -> Path:
        return variant_dir(self.dir, slug)


def _pr_component(directory_name: str) -> str:
    """The `<pr_number>` part of a PR or legacy entry directory name (`672` from both `672` and
    `672_0`)."""
    return directory_name.split("_", 1)[0]


def is_walkable(path: Path) -> bool:
    """Directories the walk descends into.

    The `_`/`.` prefix rule excludes caches and hidden directories at every level.
    Layout checks share this rule so they inspect the same directories as discovery.
    """
    return path.is_dir() and not path.name.startswith(("_", "."))


def variant_entry_dirs(directory: Path) -> list[Path]:
    """Return all e<index> task directories in numeric index order."""
    matches = (
        (match, path)
        for path in directory.iterdir()
        if path.is_dir() and (match := VARIANT_ENTRY_PATTERN.match(path.name))
    )
    return [path for _, path in sorted(matches, key=lambda pair: int(pair[0].group(1)))]


def _walk_repos(root: Path | None = None):
    """Per repo directory: its walkable children, each child's discoverable `e<N>` variants, and the
    PR numbers those variants supersede.

    Shared traversal keeps legacy and nested task discovery consistent.
    """
    root = root or ENTRIES_DIR
    if not root.exists():
        return
    for repo_dir in sorted(root.iterdir()):
        if not is_walkable(repo_dir):
            continue
        children = [child for child in sorted(repo_dir.iterdir()) if is_walkable(child)]
        variants_by_child = {
            child.name: [path for path in variant_entry_dirs(child) if (path / "__init__.py").exists()]
            for child in children
        }
        superseded = {
            _pr_component(name) for name, variants in variants_by_child.items() if variants
        }
        yield repo_dir, children, variants_by_child, superseded


def list_entries(root: Path | None = None) -> list[TaskID]:
    """Every entry under `root`, ordered by repo, then PR, then variant index.

    An entry is a directory holding an `__init__.py` (entries are importable packages) either two
    levels down (legacy flat layout) or three (a PR's `e<index>` variant). `__init__.py` is the
    only gate, so a PR directory carrying metadata but no variants yet contributes nothing — it is
    invisible rather than half-registered.

    A PR's discoverable variants supersede its legacy `<pr_number>_<index>` siblings, so a corpus
    part-way through migration lists each PR exactly once, under whichever layout is complete.

    Ordering is per-level rather than a sort of the joined ids: the two agree on the current corpus
    but diverge whenever a repo name is a prefix of another (`a-b/1` vs `a/1`), and callers surface
    this order directly to users. Variants sort numerically, so `e2` precedes `e10`.
    """
    entries = []
    for repo_dir, children, variants_by_child, superseded in _walk_repos(root):
        for child in children:
            if variants := variants_by_child[child.name]:
                entries.extend(
                    TaskID(f"{repo_dir.name}/{child.name}/{path.name}", repo_dir.parent)
                    for path in variants
                )
            elif (child / "__init__.py").exists() and _pr_component(child.name) not in superseded:
                entries.append(TaskID(f"{repo_dir.name}/{child.name}", repo_dir.parent))
    return entries


def get_entry(entry_id: str, root: Path | None = None) -> TaskID:
    """Resolve an identifier (e.g. from argparse) to a registered TaskID.

    Resolve against the supplied repository or the package registry; raise ValueError
    if the entry directory does not exist.
    """
    entry = TaskID(str(entry_id), root)
    if not entry.dir.exists():
        raise ValueError(
            f"Unknown benchmark entry: {entry_id!r} "
            f"(no directory at {entry.dir})."
        )
    return entry


def get_entry_dir(entry_id: str) -> Path:
    """Return the directory path for an entry identifier."""
    return get_entry(entry_id).dir
