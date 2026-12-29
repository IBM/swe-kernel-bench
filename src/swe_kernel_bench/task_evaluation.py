"""Read recorded source-versus-target timings without execution or scoring policy.

Undeclared diagnostic fields survive loading and serialization alongside the
validated measurement fields.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MemoryStats(BaseModel):
    """Peak GPU memory measurements in megabytes."""

    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)

    median_peak_mb: float | None = None
    max_peak_mb: float | None = None
    min_peak_mb: float | None = None


class TimingStats(BaseModel):
    """Timing measurements in milliseconds; failed measurements may carry only an error."""

    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)

    median: float | None = None
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    num_iters: int | None = None
    times: list[float] = Field(default_factory=list)
    memory: MemoryStats | None = None
    error: str | None = None


class WorkloadBase(BaseModel):
    """Recorded source timings, input state and correctness diagnostics for one workload."""

    model_config = ConfigDict(extra="allow")

    workload: str | None = None
    source_baseline_ms: dict[str, float | None] = Field(default_factory=dict)
    source_baseline_stats: dict[str, TimingStats] = Field(default_factory=dict)
    max_abs_error: float | None = None
    # Tolerances make numerical errors interpretable across output dtypes: fp8 may use
    # rtol=0.125 while fp32 uses 1e-4, so the same error can imply different verdicts.
    mean_abs_error: float | None = None
    atol: float | None = None
    rtol: float | None = None
    # Participant outcomes and input-generation failures describe independent events.
    target_correctness_basis: str | None = None
    source_outcome: str | None = None
    source_error: str | None = None
    inputs_oom: bool = False
    inputs_error: str | None = None
    # An inconclusive input-variation check sets inputs_uncomparable; identical inputs
    # across sampled seeds set inputs_deterministic.
    # The error distinguishes a probe OOM from an unsupported comparison.
    inputs_uncomparable: bool = False
    inputs_deterministic: bool = False
    inputs_variance_check_error: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_missing_source_baselines(cls, data):
        """Preserve explicit empty baseline maps in recorded rows without source timings."""
        if not isinstance(data, dict) or "source_baseline_ms" in data:
            return data
        return {**data, "source_baseline_ms": {}, "source_baseline_stats": {}}


class SoloWorkload(WorkloadBase):
    """One optimized implementation measured against source baselines for a workload."""

    target_ms: float | None = None
    target_stats: TimingStats | None = None
    n_correctness_trials: int | None = None
    passed: bool | None = False
    target_outcome: str | None = None
    target_error: str | None = None

    @property
    def correct(self) -> bool | None:
        """The recorded verdict; None means unverified. Outcomes do not replace it."""
        return self.passed


class RunBase(BaseModel):
    """Recorded status and measurement provenance for one run."""

    model_config = ConfigDict(extra="allow")

    status: str = "success"
    timestamp: str | None = None
    error: str | None = None
    metadata: dict = Field(default_factory=dict)
    infra_fingerprint: str | None = None
    aggregate: dict = Field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status == "success"

    @property
    def gpu(self) -> str | None:
        return self.metadata.get("gpu")


class SoloRun(RunBase):
    """Source-versus-implementation measurements from one recorded solo run."""

    workloads: list[SoloWorkload] = Field(default_factory=list)


class TaskEvaluation(BaseModel):
    """A target.json file: solo target-vs-source runs."""

    filename: ClassVar[str] = "results/target.json"

    model_config = ConfigDict(extra="allow")
    entry: str
    impl: Literal["target"]
    runs: list[SoloRun] = Field(default_factory=list)

    @classmethod
    def from_json_bytes(cls, json_bytes: bytes) -> TaskEvaluation:
        """Validate captured reference bytes without changing recording metadata."""
        return cls.model_validate(json.loads(json_bytes))

    @classmethod
    def load(cls, path: str | Path) -> TaskEvaluation:
        """Read a task's target.json; paired solution results are outside this reader."""
        return cls.from_json_bytes(Path(path).read_bytes())

    def latest(self, gpu: str | None = None) -> SoloRun | None:
        """Return the last matching run, preserving its recorded status.

        GPU names match the recorded device string.
        """
        return next((run for run in reversed(self.runs)
                     if gpu is None or run.gpu == gpu), None)
