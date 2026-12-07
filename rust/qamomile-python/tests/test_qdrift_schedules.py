"""Coefficient-only qDRIFT preparation across the native Python boundary."""

import math
import sys

import pytest

from qamomile import _qamomile_native as native


def test_qdrift_step_count_uses_the_full_bound() -> None:
    """The derived count satisfies the bound and one fewer step does not."""
    steps = native.qdrift_step_count([0.8, 0.6, -0.4], 1.2, 0.01)
    assert type(steps) is int
    assert steps == 938
    assert native.qdrift_step_count([0.8, 0.6, -0.4], -1.2, 0.01) == steps
    scale = math.fsum([0.8, 0.6, 0.4]) * 1.2
    assert 2 * scale**2 / steps * math.exp(2 * scale / steps) <= 0.01
    assert 2 * scale**2 / (steps - 1) * math.exp(2 * scale / (steps - 1)) > 0.01


def test_qdrift_step_count_supports_scalar_and_zero_time_evolution() -> None:
    """Exact scalar evolution and zero time request only the minimum count."""
    assert native.qdrift_step_count([], 5.0, 0.001) == 1
    assert native.qdrift_step_count([1.0], 0.0, 0.001) == 1


@pytest.mark.parametrize(
    "time,epsilon",
    (
        (1.0, 0.0),
        (1.0, -0.1),
        (1.0, math.inf),
        (1.0, math.nan),
        (-math.inf, 0.1),
        (math.inf, 0.1),
        (math.nan, 0.1),
    ),
)
def test_qdrift_step_count_rejects_invalid_error_targets(
    time: float, epsilon: float
) -> None:
    """Invalid tolerance and time fail even for an empty coefficient list."""
    with pytest.raises(ValueError, match="Q7757"):
        native.qdrift_step_count([], time, epsilon)


def test_qdrift_step_count_handles_extreme_scales_without_sampling() -> None:
    """Logarithmic comparison preserves tiny tolerances and rejects huge counts."""
    assert native.qdrift_step_count([1e-160], 1.0, 1e-322) == 203
    with pytest.raises(ValueError, match="Q7758"):
        native.qdrift_step_count([1.0], 1.0, math.ulp(0.0))


def test_qdrift_schedules_project_indices_and_signed_scales() -> None:
    """The bridge exposes only ordinary indices and evolution multipliers."""
    schedules = native.qdrift_schedules([1.0, -3.0], 64, 2, b"\x07")
    assert isinstance(schedules, list) and len(schedules) == 2
    assert {term for schedule in schedules for term, _ in schedule} == {0, 1}
    for schedule in schedules:
        assert len(schedule) == 64
        for term, scale in schedule:
            assert scale == (4.0 / 64 if term == 0 else -4.0 / 64)


def test_qdrift_seed_bytes_are_canonicalized_before_sampling() -> None:
    """Equivalent signed byte encodings denote the same arbitrary integer."""
    for short, extended in ((b"\x07", b"\x07\x00"), (b"\xff", b"\xff\xff")):
        result = native.qdrift_schedules([1.0, 1.0], 64, 2, short)
        assert result == native.qdrift_schedules([1.0, 1.0], 64, 2, extended)
        assert result == native.qdrift_schedules([1.0, 1.0], 64, 4, short)[:2]
    large = (2**300 + 7).to_bytes(38, "little", signed=True)
    assert native.qdrift_schedules([1.0, 1.0], 64, 1, large) != native.qdrift_schedules(
        [1.0, 1.0], 64, 1, b"\x07"
    )


def test_qdrift_omitted_and_none_seeds_use_fresh_randomness() -> None:
    """The optional seed requests fresh draws without Python RNG state."""
    first = native.qdrift_schedules([1.0, 1.0], 128, 1)
    second = native.qdrift_schedules([1.0, 1.0], 128, 1, None)
    assert first != second


@pytest.mark.parametrize("coefficients", ([], [0.0], [math.inf], [math.nan]))
def test_qdrift_rejects_invalid_coefficients(coefficients: list[float]) -> None:
    """Invalid numerical inputs fail before any circuit data is produced."""
    with pytest.raises(ValueError, match="Q7753"):
        native.qdrift_schedules(coefficients, 1, 1, b"\x00")


@pytest.mark.parametrize("steps,count", ((0, 1), (1, 0), (sys.maxsize, 2)))
def test_qdrift_rejects_invalid_or_unallocatable_sizes(steps: int, count: int) -> None:
    """Only actual count and platform-allocation constraints limit schedules."""
    with pytest.raises(ValueError, match="Q7751|Q7754"):
        native.qdrift_schedules([1.0], steps, count, b"\x00")
