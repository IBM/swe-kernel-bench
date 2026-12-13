"""Installed releases retain applicable license texts and resolvable attribution."""

from importlib.metadata import distribution
from pathlib import Path
import re

import swe_kernel_bench


def test_distribution_metadata_includes_every_installed_legal_document():
    package_root = Path(swe_kernel_bench.__file__).parent
    installed_distribution = distribution("swe-kernel-bench")
    expression = installed_distribution.metadata["License-Expression"]
    assert "Apache-2.0" in expression
    assert "CC-BY-4.0" in expression
    assert "LicenseRef-Upstream-Task-Code" in expression

    legal_documents = [
        path for path in (package_root / "third_party_licenses").rglob("*") if path.is_file()
    ]
    legal_documents.extend((package_root / "entries").glob("*/ATTRIBUTION.md"))
    declared_files = set(installed_distribution.metadata.get_all("License-File", []))
    assert {"LICENSE", "LICENSE-DATA", "ATTRIBUTION.md",
            "src/swe_kernel_bench/third_party_licenses/README.md"} <= declared_files
    packaged_license_files = {
        path.as_posix().split(".dist-info/licenses/", 1)[1]: installed_distribution.locate_file(path)
        for path in installed_distribution.files or []
        if ".dist-info/licenses/" in path.as_posix()
    }
    for legal_document in legal_documents:
        relative_path = "src/swe_kernel_bench/" + legal_document.relative_to(package_root).as_posix()
        assert relative_path in declared_files
        assert packaged_license_files[relative_path].read_bytes() == legal_document.read_bytes()
    assert declared_files <= packaged_license_files.keys()


def test_installed_repository_attribution_links_resolve():
    package_root = Path(swe_kernel_bench.__file__).parent
    attribution_files = list((package_root / "entries").glob("*/ATTRIBUTION.md"))
    assert attribution_files
    assert not (package_root / "entries/third_party_licenses").exists()
    for attribution_file in attribution_files:
        for target in re.findall(r"\]\(([^)]+)\)", attribution_file.read_text()):
            if "://" not in target:
                referenced_file = attribution_file.parent / target.split("#", 1)[0]
                assert referenced_file.is_file(), f"Missing attribution target: {referenced_file}"
