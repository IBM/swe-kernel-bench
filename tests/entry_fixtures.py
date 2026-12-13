"""Synthetic task trees for discovery and allocation tests."""

import pytest


def make_entry(root, *parts):
    """Create a discoverable entry directory (the `__init__.py` is what makes it one)."""
    directory = root.joinpath(*parts)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "__init__.py").write_text("")
    return directory


@pytest.fixture
def entries_root(tmp_path):
    """A tree containing one valid entry of each layout, plus every kind of directory that is not
    one."""
    root = tmp_path / "entries"
    make_entry(root, "owner_repo", "42", "e0")
    make_entry(root, "owner_repo", "42", "e1")
    make_entry(root, "owner_repo", "44_0")

    # Not an importable package -> not an entry, at either depth.
    (root / "owner_repo" / "43_0").mkdir()
    (root / "owner_repo" / "45" / "e0").mkdir(parents=True)

    # A PR's own directory is not an entry: it holds metadata and the decomposition record.
    (root / "owner_repo" / "42" / "metadata.yaml").write_text("repo: owner/repo\n")

    # Directories inside an entry are never mistaken for variants.
    for name in ("results", "extractions", "solutions"):
        (root / "owner_repo" / "44_0" / name).mkdir()

    # Underscore- and dot-prefixed dirs at the entry level: __pycache__, .extraction_work.
    for name in ("__pycache__", ".extraction_work"):
        make_entry(root, "owner_repo", name)

    # ... and at the repo level.
    for name in ("_scratch", ".hidden"):
        make_entry(root, name, "1_0")

    return root
