"""Task identifiers, file paths and discovery on synthetic repositories."""

import pytest

from swe_kernel_bench.entries import ENTRIES_DIR, TaskID, list_entries, impl_source_path, impl_result_path
from entry_fixtures import make_entry, entries_root as entries_root


def test_entry_id_is_a_plain_string():
    """Ids are logged, used as dict keys, and serialized into result JSON as bare strings."""
    entry_id = TaskID("linkedin_Liger-Kernel/843_0")
    assert entry_id == "linkedin_Liger-Kernel/843_0"
    assert f"{entry_id}" == "linkedin_Liger-Kernel/843_0"
    assert {"linkedin_Liger-Kernel/843_0": 1}[entry_id] == 1


def test_entry_id_components():
    entry = TaskID("linkedin_Liger-Kernel/843/e0")
    assert entry.repo_slug == "linkedin_Liger-Kernel"
    assert entry.pr_number == 843
    # Cluster job names must be a single path segment with no separators.
    assert entry.slug == "linkedin_Liger-Kernel_843_e0"


def test_pr_number_reads_both_layouts():
    """Callers group entries by PR without caring which layout an entry is still in."""
    assert TaskID("owner_repo/843/e1").pr_number == 843
    assert TaskID("owner_repo/843_1").pr_number == 843


def test_root_defaults_to_the_registry():
    assert TaskID("owner_repo/42/e0").dir == ENTRIES_DIR / "owner_repo" / "42" / "e0"


def test_rewrapping_preserves_the_tree(tmp_path):
    """TaskID(other) must not silently repoint at the registry.

    Losing the root here would not raise — it would resolve to a *different* entry that happens
    to share the id, which is how a sandboxed caller ends up reading or deleting real corpus files.
    """
    entry = TaskID("owner_repo/42/e0", tmp_path)
    assert TaskID(entry).dir == entry.dir
    # A bare string has no tree of its own, so it takes the registry.
    assert TaskID(str(entry)).dir != entry.dir


def test_not_yaml_safe(tmp_path):
    """Documented sharp edge: a TaskID must be str()-ed before entering a YAML document."""
    import yaml
    entry = TaskID("owner_repo/42_0", tmp_path)
    with pytest.raises(yaml.YAMLError):
        yaml.safe_dump({"entry": entry})
    assert yaml.safe_dump({"entry": str(entry)}).strip() == "entry: owner_repo/42_0"


def test_only_package_dirs_are_entries(entries_root):
    assert list_entries(entries_root) == [
        "owner_repo/42/e0", "owner_repo/42/e1", "owner_repo/44_0",
    ]


def test_entries_know_their_own_directory(entries_root):
    entry = list_entries(entries_root)[0]
    assert isinstance(entry, TaskID)
    assert entry.dir == entries_root / "owner_repo" / "42" / "e0"


def test_variants_sort_numerically(tmp_path):
    """`e10` after `e2`, so a listing does not read as shuffled once a PR passes ten variants."""
    root = tmp_path / "entries"
    for index in (0, 2, 10):
        make_entry(root, "owner_repo", "42", f"e{index}")
    assert list_entries(root) == ["owner_repo/42/e0", "owner_repo/42/e2", "owner_repo/42/e10"]


def test_missing_root_is_empty_not_an_error(tmp_path):
    assert list_entries(tmp_path / "absent") == []


def test_variants_supersede_their_legacy_siblings(tmp_path):
    """A migrated PR is listed once, under the new layout, without its legacy dirs being touched."""
    root = tmp_path / "entries"
    legacy_first = make_entry(root, "owner_repo", "42_0")
    make_entry(root, "owner_repo", "42_1")
    make_entry(root, "owner_repo", "42", "e0")

    assert list_entries(root) == ["owner_repo/42/e0"]
    assert (legacy_first / "__init__.py").exists()   # de-registered by shadowing, not by a write


def test_a_pr_dir_without_variants_supersedes_nothing(tmp_path):
    """The window S3 opens: PR-level metadata is written before decomposition has run.

    Superseding on the PR directory's mere existence would drop the entry from the corpus for the
    whole of that window, so the rule keys on a *discoverable* variant instead.
    """
    root = tmp_path / "entries"
    make_entry(root, "owner_repo", "42_0")
    (root / "owner_repo" / "42").mkdir()
    (root / "owner_repo" / "42" / "metadata.yaml").write_text("repo: owner/repo\n")

    assert list_entries(root) == ["owner_repo/42_0"]


def test_only_the_same_prs_siblings_are_superseded(tmp_path):
    root = tmp_path / "entries"
    make_entry(root, "owner_repo", "42_0")
    make_entry(root, "owner_repo", "420_0")
    make_entry(root, "owner_repo", "42", "e0")

    assert list_entries(root) == ["owner_repo/42/e0", "owner_repo/420_0"]


def test_is_variant_reads_the_layout_off_the_id():
    assert TaskID("owner_repo/843/e0").is_variant
    assert TaskID("owner_repo/843/e10").is_variant
    assert not TaskID("owner_repo/843_0").is_variant


def test_content_file_locations(tmp_path):
    """Every artifact an entry owns, relative to its own directory."""
    entry = TaskID("owner_repo/42/e0", tmp_path)
    assert entry.dir == tmp_path / "owner_repo" / "42" / "e0"

    def rel(path):
        return path.relative_to(entry.dir).as_posix()

    assert rel(entry.metadata_file) == "metadata.yaml"
    assert rel(entry.init_file) == "__init__.py"
    assert rel(entry.source_file) == "source.py"
    assert rel(entry.target_file) == "target.py"
    assert rel(entry.infra_file) == "infra.py"
    assert rel(entry.target_result_file) == "results/target.json"
    assert rel(entry.result_file("source")) == "results/source.json"
    assert rel(entry.variant_dir("oneshot__opus-4-6")) == "solutions/oneshot__opus-4-6"
    assert rel(entry.impl_file("solution", "oneshot__opus-4-6")) == \
        "solutions/oneshot__opus-4-6/solution.py"
    assert rel(entry.result_file("solution", "oneshot__opus-4-6")) == \
        "solutions/oneshot__opus-4-6/result.json"


def test_impl_paths(tmp_path):
    assert impl_source_path(tmp_path, "target") == tmp_path / "target.py"
    assert impl_result_path(tmp_path, "target") == tmp_path / "results" / "target.json"
    assert impl_source_path(tmp_path, "solution", "profile__opus-4-6") == tmp_path / "solutions" / "profile__opus-4-6" / "solution.py"
    assert impl_result_path(tmp_path, "solution", "profile__opus-4-6") == tmp_path / "solutions" / "profile__opus-4-6" / "result.json"


def test_impl_paths_require_saved_solution_for_solution(tmp_path):
    with pytest.raises(ValueError):
        impl_source_path(tmp_path, "solution")
    with pytest.raises(ValueError):
        impl_result_path(tmp_path, "solution")
