"""Lazy Python reflection of already verified native source and preparations.

The native compiler remains the sole owner. SDK adapters consume its handle;
editable Python QCore is decoded only when a consumer actually reads IR fields.
No graph edit, type decision or persistence format is introduced here.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from threading import RLock
from typing import Any

from ._native import compiler as native
from .errors import VerificationError
from .ir import Constant, Function, PortableValue, Program


def _checked_header(owner: Any) -> Any:
    """Inspect a checked native owner without walking its Python projection.

    Args:
        owner (Any): Required native verified-program typestate.

    Returns:
        Any: Supported immutable native header.

    Raises:
        VerificationError: If owner, inspector or header is incompatible.
    """
    from .serialization import SCHEMA_MAJOR, SCHEMA_MINOR, _verify_native_program

    constructor = getattr(native, "VerifiedProgramHandle", None)
    header_type = getattr(native, "ProgramHeader", None)
    if not isinstance(constructor, type) or not isinstance(owner, constructor):
        raise VerificationError(
            "Q4002: native verified Program ownership is unavailable"
        )
    try:
        header = _verify_native_program(owner)
        if not isinstance(header_type, type) or not isinstance(header, header_type):
            raise ValueError(
                "Q4002: native program verification returned a malformed header"
            )
        digest = bytes.fromhex(header.package_digest)
        if not (
            header.verified is True
            and header.schema_major == SCHEMA_MAJOR
            and header.schema_minor == SCHEMA_MINOR
            and header.module_name
            and header.entrypoint
            and header.function_count > 0
            and header.constant_count >= 0
            and header.type_count > 0
            and header.operation_count >= 0
            and len(digest) == 32
            and digest.hex() == header.package_digest
        ):
            raise ValueError(
                "Q4002: native program verification returned a malformed header"
            )
    except (AttributeError, TypeError, ValueError) as error:
        raise VerificationError(str(error)) from error
    return header


class _NativeProgramView(Program):
    """Expose ordinary Program fields over one retained verified native owner.

    A native owner constructs the internal view. The ordinary Program constructor
    fields are also accepted so ``dataclasses.replace`` continues to make a new,
    independently verified program. Inspection/editing/pickling observes the same
    canonical QCore as the former eager projection.

    Args:
        module_name (str | None): Replacement module name.
        functions (tuple[Function, ...] | None): Replacement declarations.
        constants (tuple[Constant, ...] | None): Replacement constants.
        entrypoint (str | None): Replacement entrypoint.
        const_bindings (tuple[tuple[str, PortableValue], ...]): Replacement Consts.
        owner (Any): Internal immutable native owner, exclusive with replacements.
        expected_digest (bytes | None): Independent source package digest for
            restored input, or None for native-only preparation adoption.
    """

    __slots__ = ("_view",)
    _view: Program | None

    def __init__(
        self,
        module_name: str | None = None,
        functions: tuple[Function, ...] | None = None,
        constants: tuple[Constant, ...] | None = None,
        entrypoint: str | None = None,
        const_bindings: tuple[tuple[str, PortableValue], ...] = (),
        *,
        owner: Any = None,
        expected_digest: bytes | None = None,
    ) -> None:
        """Adopt native authority or construct an independently checked replacement.

        Args:
            module_name (str | None): Replacement module identity.
            functions (tuple[Function, ...] | None): Replacement declarations.
            constants (tuple[Constant, ...] | None): Replacement constants.
            entrypoint (str | None): Replacement callable.
            const_bindings (tuple[tuple[str, PortableValue], ...]): Replacement Consts.
            owner (Any): Internal already verified source or preparation.
            expected_digest (bytes | None): Expected restored package identity,
                or None when no independent source image is supplied.

        Raises:
            TypeError: If native and replacement inputs are mixed or the
                expected digest is invalid.
            VerificationError: If native metadata or replacement source is invalid.
        """
        if owner is None:
            if expected_digest is not None:
                raise TypeError("expected digest requires a native Program owner")
            if (
                module_name is None
                or functions is None
                or constants is None
                or entrypoint is None
            ):
                raise TypeError(
                    "Program replacement requires its ordinary source fields"
                )
            constructed = Program(
                module_name, functions, constants, entrypoint, const_bindings
            )
            view: Program | None = constructed
        else:
            if (
                any(
                    item is not None
                    for item in (module_name, functions, constants, entrypoint)
                )
                or const_bindings
            ):
                raise TypeError("native Program view cannot override source fields")
            view = None
            header = _checked_header(owner)
            if expected_digest is not None:
                if type(expected_digest) is not bytes or len(expected_digest) != 32:
                    raise TypeError("expected Program digest must contain 32 bytes")
                if header.package_digest != expected_digest.hex():
                    raise VerificationError(
                        "Q4002: native Program header disagrees with the source package"
                    )
            module_name, entrypoint = header.module_name, header.entrypoint
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_owner_lock", RLock())
        object.__setattr__(self, "_view", view)
        object.__setattr__(self, "module_name", module_name)
        object.__setattr__(self, "entrypoint", entrypoint)

    def _materialize(self) -> Program:
        """Decode source fields only for a reflection/editing consumer.

        Returns:
            Program: Ordinary checked projection of the same native owner.
        """
        from .serialization import _decode_owned_program

        with self._owner_lock:
            view = self._view
            if view is None:
                view = _decode_owned_program(self._native_program())
                object.__setattr__(self, "_view", view)
            return view

    def _verified_header(self) -> Any:
        """Check native metadata without forcing unrelated Python reflection.

        Returns:
            Any: Supported native header.

        Raises:
            VerificationError: If inspection is unavailable or incompatible.
        """
        return _checked_header(self._native_program())

    @property
    def functions(self) -> tuple[Function, ...]:
        """Reflect the verified declaration graph.

        Returns:
            tuple[Function, ...]: Canonical verified declarations.
        """
        return self._materialize().functions

    @property
    def constants(self) -> tuple[Constant, ...]:
        """Reflect verified module constants.

        Returns:
            tuple[Constant, ...]: Canonical constants.
        """
        return self._materialize().constants

    @property
    def const_bindings(self) -> tuple[tuple[str, PortableValue], ...]:
        """Reflect the specialized entry's Const bindings.

        Returns:
            tuple[tuple[str, PortableValue], ...]: Canonical binding rows.
        """
        return self._materialize().const_bindings

    def __setattr__(self, name: str, value: object) -> None:
        """Reject changes to source fields and private reflection state.

        Args:
            name (str): Attempted field name.
            value (object): Attempted replacement.

        Raises:
            FrozenInstanceError: Always.
        """
        raise FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        """Reject deleting immutable source state.

        Args:
            name (str): Attempted field name.

        Raises:
            FrozenInstanceError: Always.
        """
        raise FrozenInstanceError(f"cannot delete field {name!r}")

    def __eq__(self, other: object) -> bool:
        """Compare the same source fields as an ordinary Program.

        Args:
            other (object): Candidate Program.

        Returns:
            bool: Ordinary structural equality after reflection.
        """
        if not isinstance(other, Program):
            return NotImplemented
        return self._materialize() == (
            other._materialize() if isinstance(other, _NativeProgramView) else other
        )

    def __hash__(self) -> int:
        """Hash the ordinary immutable Program value.

        Returns:
            int: Source-field hash independent of native-owner identity.
        """
        return hash(self._materialize())

    def __repr__(self) -> str:
        """Represent the same canonical source as an ordinary Program.

        Returns:
            str: Ordinary source representation after reflection.
        """
        return repr(self._materialize())

    def __reduce__(self) -> tuple[object, tuple[bytes]]:
        """Persist through the public Program decoder without a private facade name.

        Returns:
            tuple: Ordinary canonical source reconstruction, excluding the owner.
        """
        return Program.from_bytes, (self.to_bytes(),)
