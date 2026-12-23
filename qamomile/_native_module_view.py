"""Lazy Python reflection of an eagerly verified native source Module."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from threading import RLock
from typing import Any

from ._native import compiler as native
from .errors import SpecializationError, VerificationError
from .ir import Constant, Function, Module
from .types import TypeSpec


def _checked_module_header(owner: Any) -> Any:
    """Require native authority and supported source-module metadata.

    Args:
        owner (Any): Retained verified Module handle.

    Returns:
        Any: Native verified Module header.

    Raises:
        VerificationError: If ownership, inspection or metadata is incompatible.
    """
    from .serialization import SCHEMA_MAJOR, SCHEMA_MINOR

    constructor = getattr(native, "VerifiedModuleHandle", None)
    header_type = getattr(native, "ModuleHeader", None)
    inspect = getattr(native, "inspect_module", None)
    if (
        not isinstance(constructor, type)
        or not isinstance(owner, constructor)
        or not callable(inspect)
    ):
        raise VerificationError(
            "Q4002: native verified Module ownership is unavailable"
        )
    try:
        header = inspect(owner)
        if not isinstance(header_type, type) or not isinstance(header, header_type):
            raise ValueError(
                "Q4002: native module verification returned a malformed header"
            )
        digest = bytes.fromhex(header.package_digest)
        if not (
            header.verified is True
            and header.schema_major == SCHEMA_MAJOR
            and header.schema_minor == SCHEMA_MINOR
            and header.module_name
            and all(
                type(getattr(header, name)) is int and getattr(header, name) >= 0
                for name in (
                    "function_count",
                    "constant_count",
                    "type_count",
                    "operation_count",
                    "pending_cleanup_obligation_count",
                )
            )
            and len(digest) == 32
            and digest.hex() == header.package_digest
        ):
            raise ValueError(
                "Q4002: native module verification returned a malformed header"
            )
    except (AttributeError, TypeError, ValueError) as error:
        raise VerificationError(str(error)) from error
    return header


class _NativeModuleView(Module):
    """Expose immutable Module fields while retaining checked native authority.

    Args:
        module_name (str | None): Replacement module identity.
        functions (tuple[Function, ...] | None): Replacement declarations.
        constants (tuple[Constant, ...] | None): Replacement constants.
        owner (Any): Internal native owner, exclusive with replacement fields.
        expected_digest (bytes | None): Independent restored-source digest.
    """

    __slots__ = ("_owner", "_owner_lock", "_view")
    _owner: Any
    _owner_lock: Any
    _view: Module | None

    def __init__(
        self,
        module_name: str | None = None,
        functions: tuple[Function, ...] | None = None,
        constants: tuple[Constant, ...] | None = None,
        *,
        owner: Any = None,
        expected_digest: bytes | None = None,
    ) -> None:
        """Adopt verified ownership or verify a dataclass replacement normally.

        Args:
            module_name (str | None): Replacement module identity.
            functions (tuple[Function, ...] | None): Replacement declarations.
            constants (tuple[Constant, ...] | None): Replacement constants.
            owner (Any): Internal already verified native owner.
            expected_digest (bytes | None): Digest of independently restored bytes.

        Raises:
            TypeError: If owner and replacement inputs are mixed or incomplete.
            VerificationError: If the native owner/header or replacement is invalid.
        """
        if owner is None:
            if expected_digest is not None or module_name is None or functions is None:
                raise TypeError(
                    "Module replacement requires its ordinary source fields"
                )
            view: Module | None = Module(
                module_name, functions, () if constants is None else constants
            )
            constructor = getattr(native, "VerifiedModuleHandle", None)
            if not isinstance(constructor, type):
                raise VerificationError(
                    "Q4002: native verified Module ownership is unavailable"
                )
            try:
                owner = constructor(view.to_bytes())
            except ValueError as error:
                raise VerificationError(str(error)) from error
        else:
            if any(value is not None for value in (module_name, functions, constants)):
                raise TypeError("native Module view cannot override source fields")
            view = None
        header = _checked_module_header(owner)
        if expected_digest is not None:
            if type(expected_digest) is not bytes or len(expected_digest) != 32:
                raise TypeError("expected Module digest must contain 32 bytes")
            if header.package_digest != expected_digest.hex():
                raise VerificationError(
                    "Q4002: native Module header disagrees with the source package"
                )
        object.__setattr__(self, "module_name", header.module_name)
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_owner_lock", RLock())
        object.__setattr__(self, "_view", view)

    def _native_module(self) -> Any:
        """Inspect and return this immutable verified source owner.

        Returns:
            Any: Required native Module authority.
        """
        _checked_module_header(self._owner)
        return self._owner

    def _materialize(self) -> Module:
        """Reflect editable IR once, under a per-owner lock.

        Returns:
            Module: Ordinary immutable Python projection of the same source.
        """
        from .serialization import _decode_owned_module

        with self._owner_lock:
            view = self._view
            if view is None:
                view = _decode_owned_module(self._native_module())
                object.__setattr__(self, "_view", view)
            return view

    @property
    def functions(self) -> tuple[Function, ...]:
        """Return the verified declaration graph on reflection.

        Returns:
            tuple[Function, ...]: Canonical declarations with native contracts.
        """
        return self._materialize().functions

    @property
    def constants(self) -> tuple[Constant, ...]:
        """Return the verified module constants on reflection.

        Returns:
            tuple[Constant, ...]: Canonical portable constants.
        """
        return self._materialize().constants

    def _resolve_entrypoint(self, name: str) -> str:
        """Resolve a selector using native declarations without reflecting bodies.

        Args:
            name (str): Local or qualified source selector.

        Returns:
            str: Checked qualified symbol.

        Raises:
            SpecializationError: If resolution is unavailable or ambiguous.
            VerificationError: If the native result is malformed.
        """
        resolve = getattr(native, "resolve_module_entrypoint", None)
        if not callable(resolve):
            raise SpecializationError(
                "Q3000: native entrypoint resolution is unavailable"
            )
        try:
            owner = self._native_module()
            symbol = resolve(owner, name)
        except ValueError as error:
            raise SpecializationError(str(error)) from error
        if type(symbol) is not str:
            raise VerificationError(
                "Q4002: native entrypoint resolution returned a malformed symbol"
            )
        header = _checked_module_header(owner)
        if symbol not in {contract.symbol for contract in header.contracts}:
            raise VerificationError(
                "Q4002: native entrypoint resolution returned an unknown symbol"
            )
        return symbol

    def _parameter_types(self, entrypoint: str) -> dict[str, TypeSpec]:
        """Read only signature types for host Const-value portability adaptation.

        Args:
            entrypoint (str): Local or qualified source selector.

        Returns:
            dict[str, TypeSpec]: Native-verified declaration types.

        Raises:
            VerificationError: If resolved declarations disagree with native facts.
        """
        from .serialization import _MODULE_KIND, _parse_package, decode_type

        symbol = self._resolve_entrypoint(entrypoint)
        package = _parse_package(self.to_bytes(), _MODULE_KIND)
        matches = [f for f in package.functions if f.symbol == symbol]
        if len(matches) != 1:
            raise VerificationError(
                "Q4002: native entrypoint resolution returned an unknown symbol"
            )
        return {p.name: decode_type(p.value.type) for p in matches[0].parameters}

    def to_bytes(self) -> bytes:
        """Export canonical source without constructing Python IR.

        Returns:
            bytes: Canonical verified Module image.
        """
        return self._native_module().to_bytes()

    def __setattr__(self, name: str, value: object) -> None:
        """Reject modifications to immutable source and reflection state.

        Args:
            name (str): Attempted field name.
            value (object): Attempted replacement.

        Raises:
            FrozenInstanceError: Always.
        """
        raise FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        """Reject deletion of immutable source state.

        Args:
            name (str): Attempted field name.

        Raises:
            FrozenInstanceError: Always.
        """
        raise FrozenInstanceError(f"cannot delete field {name!r}")

    def __eq__(self, other: object) -> bool:
        """Compare ordinary Module values independently of owner identity.

        Args:
            other (object): Candidate source Module.

        Returns:
            bool: Structural equality after reflection.
        """
        if not isinstance(other, Module):
            return NotImplemented
        return self._materialize() == (
            other._materialize() if isinstance(other, _NativeModuleView) else other
        )

    def __hash__(self) -> int:
        """Hash the ordinary immutable Module projection.

        Returns:
            int: Source-field hash.
        """
        return hash(self._materialize())

    def __repr__(self) -> str:
        """Represent ordinary source fields without exposing native ownership.

        Returns:
            str: Ordinary Module representation.
        """
        return repr(self._materialize())

    def __reduce__(self) -> tuple[object, tuple[bytes]]:
        """Persist through the public canonical Module decoder.

        Returns:
            tuple: Source reconstruction without a process-local native owner.
        """
        return Module.from_bytes, (self.to_bytes(),)
