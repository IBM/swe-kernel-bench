"""Declared output layout requirements on CPU tensors."""

import pytest

torch = pytest.importorskip("torch")

from swe_kernel_bench.output_layout import OutputLayout, output_layout_error


@pytest.mark.parametrize("rows,columns", [(4, 3), (1, 3), (4, 1), (1, 1)])
def test_column_major_including_singletons(rows, columns):
    scales = torch.empty(columns, rows).T
    assert output_layout_error((None, scales), [OutputLayout(1, "column_major")]) is None


def test_column_major_checks_only_the_required_first_stride():
    scales = torch.empty_strided((4, 3), (1, 8))
    assert output_layout_error((None, scales), [OutputLayout(1, "column_major")]) is None
    # A singleton first dimension does not waive the consumer's explicit stride requirement.
    assert output_layout_error((None, torch.empty(1, 3)), [OutputLayout(1, "column_major")])


@pytest.mark.parametrize("output", [(), (None,), (torch.ones(2),), (None, 5), (None, torch.ones(3))])
def test_missing_non_tensor_or_non_matrix_required_output_is_rejected(output):
    assert output_layout_error(output, [OutputLayout(1, "column_major")])
