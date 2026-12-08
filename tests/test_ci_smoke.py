# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Demonstrate that pull-request CI discovers and runs a mocked test."""

from unittest.mock import Mock


def test_mocked_check_runs():
    mocked_check = Mock(return_value="passed")

    assert mocked_check("swe-kernel-bench") == "passed"
    mocked_check.assert_called_once_with("swe-kernel-bench")
