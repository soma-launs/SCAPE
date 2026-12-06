"""Exact area/aspect alignment, independent of NumPy and GPU packages."""

from math import isqrt
from operator import index


def _positive_integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def aligned_output_size(
    width: int,
    height: int,
    max_area: int,
    *,
    width_alignment: int = 16,
    height_alignment: int = 16,
) -> tuple[int, int]:
    """Return (width, height) after independently flooring both aligned axes.

    Each ideal axis is sqrt(max_area * source_axis / other_source_axis).
    Integer square root of its rational square avoids floating-point rounding
    across an alignment boundary. This preserves genuine floors, including
    dimensions just below a boundary, and cannot exceed max_area in product.
    Dimensions, area and alignments use the positive integer index protocol;
    floats/bools are rejected rather than silently truncated.
    """
    width = _positive_integer(width, "width")
    height = _positive_integer(height, "height")
    max_area = _positive_integer(max_area, "max_area")
    width_alignment = _positive_integer(width_alignment, "width_alignment")
    height_alignment = _positive_integer(height_alignment, "height_alignment")
    output_w = width_alignment * isqrt(
        (max_area * width) // (height * width_alignment ** 2)
    )
    output_h = height_alignment * isqrt(
        (max_area * height) // (width * height_alignment ** 2)
    )
    if output_w == 0 or output_h == 0:
        raise ValueError("max_area and aspect ratio cannot produce a positive aligned image")
    return output_w, output_h
