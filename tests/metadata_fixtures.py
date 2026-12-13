"""Synthetic metadata documents used by loader and update tests."""

from pathlib import Path

import pytest
import yaml


PR_METADATA = {
    "pr_url": "https://github.com/owner/repo/pull/42",
    "repo": "owner/repo",
    "pr_title": "Fuse the softmax epilogue",
    "description": "Two independent optimizations.",
    "source_type": "pytorch",
    "target_type": "triton",
}


VARIANT_METADATA = {
    "name": "softmax_epilogue",
    "variant_key": "softmax_epilogue",
    "focus": {"target": "The fused softmax epilogue in ops/softmax.py",
              "source_baseline": "The unfused pre-PR softmax in the same file",
              "exclusions": ["The layernorm kernel — a sibling variant"]},
    "target_type": "cuda",
}


@pytest.fixture
def variant_dir(tmp_path: Path) -> Path:
    """A three-level entry: <repo>/42/e0, with metadata split across the two levels."""
    pr_dir = tmp_path / "owner_repo" / "42"
    entry_dir = pr_dir / "e0"
    entry_dir.mkdir(parents=True)
    (pr_dir / "metadata.yaml").write_text(yaml.safe_dump(PR_METADATA, sort_keys=False))
    (entry_dir / "metadata.yaml").write_text(yaml.safe_dump(VARIANT_METADATA, sort_keys=False))
    return entry_dir


@pytest.fixture
def legacy_dir(tmp_path: Path) -> Path:
    """A legacy flat entry: <repo>/42_0, holding one complete document."""
    entry_dir = tmp_path / "owner_repo" / "42_0"
    entry_dir.mkdir(parents=True)
    (entry_dir / "metadata.yaml").write_text(
        yaml.safe_dump({**PR_METADATA, **VARIANT_METADATA}, sort_keys=False)
    )
    return entry_dir
