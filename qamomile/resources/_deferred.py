"""On-observation projection of compiler-owned logical resource detail.

Compilation already owns verified QCore. Retain that authority rather than
eagerly building an explanation tree that execution and SDK emission do not
consume. All mathematics and persistent evidence still come from ``logical``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import FrozenInstanceError
from threading import RLock

from qamomile._native import compiler as native
from qamomile.errors import CapabilityError, Diagnostic
from qamomile.ir import Module, Program

from .bundle import AnalysisBundle
from .metrics import (
    CIRCUIT_VIRTUAL_GATES,
    CIRCUIT_VIRTUAL_QUBITS,
    EMITTED_INSTRUCTIONS,
    MetricDefinition,
)
from .report import ResourceStudy, _metric_identifier
from .values import ResourceValue

# These adapter-owned coordinates are absent from plain logical analysis with
# no external rules. Arbitrary public projections still perform overlap checks
# against the complete native study before returning.
_EMISSION_METRICS = frozenset(
    item.identifier
    for item in (CIRCUIT_VIRTUAL_GATES, CIRCUIT_VIRTUAL_QUBITS, EMITTED_INSTRUCTIONS)
)


class _LogicalStudyOwner:
    """Resolve a plain closed-program study once, under its native work limits.

    Args:
        source (Program): Immutable verified source retained before optimization.
    """

    def __init__(self, source: Program) -> None:
        """Retain source without constructing logical counts or explanations.

        Args:
            source (Program): Verified source whose logical meaning is retained.
        """
        self.source = source
        self._result: ResourceStudy | None = None
        self._lock = RLock()

    def resolve(self) -> ResourceStudy:
        """Run the existing native analysis on first observation.

        Failed analysis is not stored; no missing or partial result becomes zero.

        Returns:
            ResourceStudy: The ordinary eager study, including source-local facts.
        """
        from . import logical

        with self._lock:
            if self._result is None:
                self._result = logical(self.source)
            return self._result


class _DeferredResourceStudy(ResourceStudy):
    """Preserve the ResourceStudy value interface while delaying its projection.

    This internal facade supports the same constructor fields for
    ``dataclasses.replace``. Ordinary user construction remains ``ResourceStudy``.
    Observation, comparison, hashing and persistence resolve the original study;
    the canonical wire format never contains a deferred state or callback.

    Args:
        metrics (tuple[tuple[str, ResourceValue], ...] | None): Explicit replacement
            metrics; supplied together with ``_bundle`` by dataclass replacement.
        _bundle (AnalysisBundle | None): Explicit replacement source and facts.
        derivations (tuple[str, ...]): Explicit replacement derivations.
        owner (_LogicalStudyOwner | None): Internal shared logical projection owner.
        overlays (tuple[tuple[str, ResourceValue], ...]): Adapter emission facts.
        overlay_derivations (tuple[str, ...]): Emission provenance in driver order.
    """

    __slots__ = (
        "_logical_owner",
        "_overlays",
        "_overlay_derivations",
        "_ready",
        "_lock",
    )
    _logical_owner: _LogicalStudyOwner | None
    _overlays: tuple[tuple[str, ResourceValue], ...]
    _overlay_derivations: tuple[str, ...]
    _ready: ResourceStudy | None
    _lock: RLock

    def __init__(
        self,
        metrics: tuple[tuple[str, ResourceValue], ...] | None = None,
        _bundle: AnalysisBundle | None = None,
        derivations: tuple[str, ...] = (),
        *,
        owner: _LogicalStudyOwner | None = None,
        overlays: tuple[tuple[str, ResourceValue], ...] = (),
        overlay_derivations: tuple[str, ...] = (),
    ) -> None:
        """Initialize a deferred projection or a checked dataclass replacement.

        Args:
            metrics (tuple[tuple[str, ResourceValue], ...] | None): Replacement data.
            _bundle (AnalysisBundle | None): Replacement native source/facts.
            derivations (tuple[str, ...]): Replacement provenance.
            owner (_LogicalStudyOwner | None): Internal lazy producer.
            overlays (tuple[tuple[str, ResourceValue], ...]): Emission coordinates.
            overlay_derivations (tuple[str, ...]): Emission stage provenance.

        Raises:
            TypeError: If replacement fields or the internal producer are ambiguous.
        """
        if owner is None:
            if metrics is None or _bundle is None or overlays or overlay_derivations:
                raise TypeError(
                    "resource replacement needs metrics and a source bundle"
                )
            ready: ResourceStudy | None = ResourceStudy(metrics, _bundle, derivations)
        else:
            if metrics is not None or _bundle is not None or derivations:
                raise TypeError("deferred resources cannot replace their source fields")
            ready = None
        object.__setattr__(self, "_logical_owner", owner)
        object.__setattr__(self, "_overlays", overlays)
        object.__setattr__(self, "_overlay_derivations", overlay_derivations)
        object.__setattr__(self, "_ready", ready)
        object.__setattr__(self, "_lock", RLock())

    def __setattr__(self, name: str, value: object) -> None:
        """Reject mutation of both inherited and internal facade fields.

        Args:
            name (str): Attempted attribute name.
            value (object): Attempted replacement.

        Raises:
            FrozenInstanceError: Always; this is an immutable resource value.
        """
        raise FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        """Reject removing immutable resource state.

        Args:
            name (str): Attempted attribute name.

        Raises:
            FrozenInstanceError: Always.
        """
        raise FrozenInstanceError(f"cannot delete field {name!r}")

    def _resolve(self) -> ResourceStudy:
        """Materialize ordinary resource data and append recorded emission facts.

        Returns:
            ResourceStudy: The canonical eager value represented by this facade.
        """
        with self._lock:
            result = self._ready
            if result is None:
                if self._logical_owner is None:
                    raise RuntimeError("resource projection has no native source")
                result = self._logical_owner.resolve()
                # Preserve one derivation for each staged emission overlay.
                if self._overlays:
                    result = result.with_metrics(
                        dict(self._overlays), derivation=self._overlay_derivations[0]
                    )
                    if len(self._overlay_derivations) > 1:
                        result = ResourceStudy(
                            result.metrics,
                            result._bundle,
                            (*result.derivations, *self._overlay_derivations[1:]),
                        )
                object.__setattr__(self, "_ready", result)
            return result

    @property
    def metrics(self) -> tuple[tuple[str, ResourceValue], ...]:
        """Return the complete native metric table on observation.

        Returns:
            tuple[tuple[str, ResourceValue], ...]: Canonical logical/emission facts.
        """
        return self._resolve().metrics

    @property
    def _bundle(self) -> AnalysisBundle:
        """Return the original source and complete native explanation facts.

        Returns:
            AnalysisBundle: The existing source-local native evidence bundle.
        """
        return self._resolve()._bundle

    @property
    def derivations(self) -> tuple[str, ...]:
        """Return canonical native analysis and emission provenance.

        Returns:
            tuple[str, ...]: Ordered derivation labels from the ordinary study.
        """
        return self._resolve().derivations

    @property
    def semantic_digest(self) -> str:
        """Return native source identity without requesting resource analysis.

        Returns:
            str: Native debug-erased source identity.
        """
        return self._semantic_source().semantic_digest

    def _semantic_source(self) -> Module | Program:
        """Retain the exact source independently of optional cost projection.

        Returns:
            Module | Program: Immutable source authority for ABI and planning.
        """
        if self._logical_owner is not None:
            return self._logical_owner.source
        return self._resolve()._semantic_source()

    def metric(self, metric: str | MetricDefinition) -> ResourceValue:
        """Read an emitted fact immediately, resolving logical detail as needed.

        Args:
            metric (str | MetricDefinition): Stable metric selector.

        Returns:
            ResourceValue: A checked emission value or native logical result.

        Raises:
            KeyError: If the ordinary native study lacks the requested coordinate.
        """
        identifier = _metric_identifier(metric)
        for name, value in self._overlays:
            if name == identifier:
                return value
        return self._resolve().metric(metric)

    def with_metrics(
        self, metrics: Mapping[str, ResourceValue], *, derivation: str
    ) -> ResourceStudy:
        """Append adapter facts without forcing unrelated logical explanations.

        Args:
            metrics (Mapping[str, ResourceValue]): Additional coordinates.
            derivation (str): Provenance of the added projection.

        Returns:
            ResourceStudy: Immutable combined view.

        Raises:
            ValueError: If a coordinate would overwrite an existing fact.
        """
        if (
            not metrics
            or not set(metrics).issubset(_EMISSION_METRICS)
            or self._logical_owner is None
        ):
            return self._resolve().with_metrics(metrics, derivation=derivation)
        merged = dict(self._overlays)
        overlap = merged.keys() & metrics.keys()
        if overlap:
            raise ValueError(
                "projection cannot overwrite earlier resource coordinates: "
                + ", ".join(sorted(overlap))
            )
        # Validate exactly as the ordinary ResourceStudy constructor does.
        if any(name != value.metric.identifier for name, value in metrics.items()):
            raise ValueError("resource metric key disagrees with its definition")
        merged.update(metrics)
        return _DeferredResourceStudy(
            owner=self._logical_owner,
            overlays=tuple(sorted(merged.items())),
            overlay_derivations=(*self._overlay_derivations, derivation),
        )

    def __eq__(self, other: object) -> bool:
        """Compare ordinary resource values, including native explanation facts.

        Args:
            other (object): Candidate resource value.

        Returns:
            bool: Equality of the fully resolved ordinary studies.
        """
        if not isinstance(other, ResourceStudy):
            return NotImplemented
        return self._resolve() == (
            other._resolve() if isinstance(other, _DeferredResourceStudy) else other
        )

    def __hash__(self) -> int:
        """Hash the represented ordinary immutable resource value.

        Returns:
            int: The same hash as the resolved study.
        """
        return hash(self._resolve())

    def __repr__(self) -> str:
        """Describe pending work without claiming absent costs are zero.

        Returns:
            str: Resolved representation or an explicit pending-detail marker.
        """
        return (
            repr(self._ready)
            if self._ready is not None
            else "ResourceStudy(<logical detail deferred>)"
        )

    def __reduce__(self) -> tuple[object, tuple[bytes]]:
        """Persist ordinary canonical data, never a producer or process lock.

        Returns:
            tuple: Reconstruction through the existing checked study decoder.
        """
        return ResourceStudy.from_bytes, (self.to_bytes(),)


def deferred_logical(program: Program) -> ResourceStudy:
    """Retain a checked compilation source for on-observation logical analysis.

    Explicit ``resources.logical`` remains eager. No semantic verification is
    deferred, and the existing native analyzer owns every eventual cost/fact.

    Args:
        program (Program): Original closed verified compilation input.

    Returns:
        ResourceStudy: Immutable source-linked logical projection.

    Raises:
        CapabilityError: If the installed native compiler lacks logical analysis.
    """
    if not callable(getattr(native, "inspect_symbolic_logical_counts", None)):
        raise CapabilityError(
            Diagnostic(
                "Q4214",
                "the native compiler does not provide inspect_symbolic_logical_counts",
            )
        )
    return _DeferredResourceStudy(owner=_LogicalStudyOwner(program))
