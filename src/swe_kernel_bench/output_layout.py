"""Explicit task output requirements, checked before snapshots or conversion."""

from dataclasses import dataclass
from typing import Literal, Sequence


@dataclass(frozen=True)
class OutputLayout:
    """Layout required at a zero-based position in the returned tuple/list."""

    output_index: int
    layout: Literal["contiguous", "column_major"]

    def __post_init__(self) -> None:
        if type(self.output_index) is not int or self.output_index < 0:
            raise ValueError("output_index must be a nonnegative integer")
        if self.layout not in ("contiguous", "column_major"):
            raise ValueError(f"unsupported output layout: {self.layout!r}")


def parse_output_layouts(requirements: list) -> list[OutputLayout]:
    """Hydrate the same contract from local JSON configs and remote CLI arguments."""
    if not isinstance(requirements, list):
        raise ValueError("output_layouts must be a list")
    return [requirement if isinstance(requirement, OutputLayout) else OutputLayout(**requirement)
            for requirement in requirements]


def output_layout_error(output, requirements: Sequence[OutputLayout]) -> str | None:
    """Check only declared requirements on original tensors, without copying them.

    column_major is the vLLM consumer's 2D stride(0) == 1 requirement. Neither
    layout imposes storage ownership, offsets, or additional stride constraints.
    Output positions are inspected before the numeric checker filters None values.
    """
    if not requirements:
        return None
    import torch

    outputs = output if isinstance(output, (tuple, list)) else (output,)
    for requirement in requirements:
        output_index = requirement.output_index
        prefix = f"output {output_index} requires {requirement.layout} layout"
        if output_index >= len(outputs):
            return f"{prefix}, but that output is missing"
        tensor = outputs[output_index]
        if not isinstance(tensor, torch.Tensor):
            return f"{prefix}, but got {type(tensor).__name__} instead of a tensor"
        if requirement.layout == "contiguous":
            valid = tensor.is_contiguous()
        else:
            valid = tensor.ndim == 2 and tensor.stride(0) == 1
        if not valid:
            return f"{prefix}; got shape={tuple(tensor.shape)}, strides={tensor.stride()}"
    return None
