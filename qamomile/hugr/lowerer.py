"""Direct lowering from prepared Qamomile semantics to Guppy-compatible HUGR."""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any, TypeAlias, cast

from qamomile._utils import coerce_nonnegative_integral, is_close_zero
from qamomile.circuit.ir.block import Block
from qamomile.circuit.ir.operation import Operation
from qamomile.circuit.ir.operation.arithmetic_operations import (
    BinOp,
    BinOpKind,
    CompOp,
    CompOpKind,
    NotOp,
)
from qamomile.circuit.ir.operation.callable import (
    CallableRef,
    CallTransform,
    InvokeOperation,
)
from qamomile.circuit.ir.operation.cast import CastOperation
from qamomile.circuit.ir.operation.classical_ops import StoreArrayElementOperation
from qamomile.circuit.ir.operation.control_flow import (
    ForOperation,
    HasNestedOps,
    IfOperation,
    LoopCarriedRebind,
    WhileOperation,
    validate_region_args,
)
from qamomile.circuit.ir.operation.control_value import control_pattern_for_value
from qamomile.circuit.ir.operation.gate import (
    ConcreteControlledU,
    ControlledUOperation,
    GateOperation,
    GateOperationType,
    MeasureOperation,
    MeasureQFixedOperation,
    MeasureQIntOperation,
    MeasureVectorOperation,
    ProjectOperation,
    ResetOperation,
)
from qamomile.circuit.ir.operation.global_phase import GlobalPhaseOperation
from qamomile.circuit.ir.operation.inverse_block import InverseBlockOperation
from qamomile.circuit.ir.operation.operation import CInitOperation, QInitOperation
from qamomile.circuit.ir.operation.pauli_evolve import PauliEvolveOp
from qamomile.circuit.ir.operation.return_operation import ReturnOperation
from qamomile.circuit.ir.operation.select import SelectOperation
from qamomile.circuit.ir.operation.shot import GetCurrentShotOperation
from qamomile.circuit.ir.operation.slice_array import (
    ReleaseSliceViewOperation,
    SliceArrayOperation,
)
from qamomile.circuit.ir.types import (
    BitType,
    FloatType,
    ObservableType,
    QubitType,
    QUIntType,
    UIntType,
)
from qamomile.circuit.ir.types.primitives import ValueType
from qamomile.circuit.ir.value import (
    ArrayValue,
    DictValue,
    TupleValue,
    Value,
    ValueBase,
    ValueLike,
    array_physical_region,
    resolve_root_array_index,
    resolve_root_qubit_address,
)
from qamomile.circuit.transpiler import (
    CallableDefinitionConflictError,
    CompilationMetadata,
    CompiledProgram,
    EmitError,
    PreparedModule,
    inline_callables,
    lower_compile_time_ifs_preserving_loop_conditions,
    pair_block_operands,
    validate_program_graph_semantics,
)
from qamomile.hugr._measurement import fuse_measure_reset, measure_free

_QuantumOrigin: TypeAlias = tuple[str, int | None]
_QuantumFootprint: TypeAlias = frozenset[_QuantumOrigin]

_BIT_COMPARISON_NAMES: Mapping[CompOpKind, str] = {
    CompOpKind.EQ: "eq",
    CompOpKind.NEQ: "xor",
}
_UINT_COMPARISON_NAMES: Mapping[CompOpKind, str] = {
    CompOpKind.EQ: "ieq",
    CompOpKind.NEQ: "ine",
    CompOpKind.LT: "ilt_u",
    CompOpKind.LE: "ile_u",
    CompOpKind.GT: "igt_u",
    CompOpKind.GE: "ige_u",
}
_FLOAT_COMPARISON_NAMES: Mapping[CompOpKind, str] = {
    CompOpKind.EQ: "feq",
    CompOpKind.NEQ: "fne",
    CompOpKind.LT: "flt",
    CompOpKind.LE: "fle",
    CompOpKind.GT: "fgt",
    CompOpKind.GE: "fge",
}


@dataclasses.dataclass(frozen=True)
class HugrCompilationPlan:
    """Describe the callable symbols emitted into one HUGR module.

    Args:
        definitions (tuple[CallableRef, ...]): Reachable body-backed callable
            definitions emitted as HUGR functions.
    """

    definitions: tuple[CallableRef, ...]


class HugrTarget:
    """Plan, lower, package, and validate a Guppy-compatible HUGR target."""

    @property
    def name(self) -> str:
        """Return the stable compilation target name.

        Returns:
            str: ``"hugr"``.
        """
        return "hugr"

    def plan(self, program: PreparedModule) -> HugrCompilationPlan:
        """Select reachable body-backed callables for HUGR functions.

        Args:
            program (PreparedModule): Prepared hierarchical semantic program.

        Returns:
            HugrCompilationPlan: Stable callable-definition order.

        Raises:
            CallableDefinitionConflictError: If one source callable produced
                multiple specialized bodies that cannot share one HUGR symbol.
        """
        validate_program_graph_semantics(program)
        for ref, variants in program.definition_variants.items():
            if len(variants) > 1:
                symbol = f"{ref.namespace}.{ref.name}@{ref.version}"
                raise CallableDefinitionConflictError(symbol)
        definitions = tuple(
            ref
            for ref, definition in program.definitions.items()
            if definition.body is not None
        )
        return HugrCompilationPlan(definitions=definitions)

    def compile(
        self,
        program: PreparedModule,
        plan: HugrCompilationPlan,
    ) -> CompiledProgram[Any]:
        """Lower a prepared semantic module directly to a HUGR package.

        Args:
            program (PreparedModule): Prepared hierarchical semantic program.
            plan (HugrCompilationPlan): Callable emission plan.

        Returns:
            CompiledProgram[Any]: HUGR package and target metadata.

        Raises:
            ImportError: If HUGR or TKET extension packages are unavailable.
            EmitError: If a semantic operation has no HUGR lowering yet.
        """
        package = _lower_module(program, plan)
        return CompiledProgram(
            artifact=package,
            abi=program.abi,
            metadata=CompilationMetadata(
                target=self.name,
                pipeline="program_graph",
                properties={
                    "extension_family": "tket",
                    "runtime_inputs": tuple(
                        name
                        for value in _entry_inputs(program.entrypoint, program.bindings)
                        for name, public in program.abi.public_inputs.items()
                        if public.uuid == value.uuid
                    ),
                },
            ),
        )

    def validate(self, artifact: Any) -> None:
        """Validate a HUGR package with the native Rust-backed validator.

        Args:
            artifact (Any): ``hugr.package.Package`` to validate.

        Raises:
            ImportError: If the HUGR package is unavailable.
            HugrCliError: If HUGR validation rejects the package.
        """
        try:
            from hugr.cli import validate
        except ImportError as error:
            raise ImportError(
                "HUGR support requires the optional 'hugr' and 'tket-exts' packages."
            ) from error
        validate(artifact.to_bytes())


def _require_hugr() -> tuple[Any, Any, Any, Any, Any]:
    """Import HUGR builders, types, values, and TKET extensions.

    Returns:
        tuple[Any, Any, Any, Any, Any]: HUGR build module, type module, value
            module, package class, and ``tket_exts`` module.

    Raises:
        ImportError: If HUGR or TKET extensions are unavailable.
    """
    try:
        import tket_exts

        import hugr.build as build
        import hugr.tys as tys
        import hugr.val as val
        from hugr.package import Package
    except ImportError as error:
        raise ImportError(
            "HUGR support requires optional 'hugr' and 'tket-exts' packages."
        ) from error
    return build, tys, val, Package, tket_exts


def _lower_module(program: PreparedModule, plan: HugrCompilationPlan) -> Any:
    """Build one HUGR package from a prepared Qamomile module.

    Args:
        program (PreparedModule): Prepared hierarchical semantic program.
        plan (HugrCompilationPlan): Callable emission plan.

    Returns:
        Any: ``hugr.package.Package`` containing one module and its TKET
            extension definitions.

    Raises:
        EmitError: If type or operation lowering is unsupported.
        ImportError: If HUGR dependencies are unavailable.
    """
    build, _, _, Package, tket_exts = _require_hugr()
    module = build.Module()
    functions: dict[CallableRef, Any] = {}

    for ref in plan.definitions:
        body = program.body(ref)
        functions[ref] = module.define_function(
            _symbol_name(ref),
            [_lower_value_type(value) for value in body.input_values],
            [_lower_value_type(value) for value in body.output_values],
        )

    entry_inputs = _entry_inputs(program.entrypoint, program.bindings)
    main = module.define_function(
        "main",
        [_lower_value_type(value) for value in entry_inputs],
        [_lower_value_type(value) for value in program.entrypoint.output_values],
        visibility="Public",
    )

    for ref in plan.definitions:
        _lower_block(program.body(ref), functions[ref], functions, None)
    _lower_block(
        program.entrypoint,
        main,
        functions,
        entry_inputs,
        bindings=program.bindings,
    )

    fuse_measure_reset(module.hugr)
    extensions = [
        tket_exts.quantum(),
        tket_exts.qsystem(),
        tket_exts.futures(),
        tket_exts.rotation(),
        tket_exts.bool(),
        tket_exts.global_phase(),
        tket_exts.qsystem_utils(),
    ]
    return Package([module.hugr], extensions)


def _symbol_name(ref: CallableRef) -> str:
    """Convert a callable reference to a valid stable HUGR symbol.

    Args:
        ref (CallableRef): Qamomile callable identity.

    Returns:
        str: Sanitized namespace, name, and version.
    """
    raw = f"{ref.namespace}__{ref.name}__v{ref.version}"
    return re.sub(r"[^A-Za-z0-9_]", "_", raw)


def _entry_inputs(block: Block, bindings: Mapping[str, Any]) -> list[ValueLike]:
    """Return runtime parameter values exposed by the HUGR entrypoint.

    Args:
        block (Block): Prepared top-level semantic block.
        bindings (Mapping[str, Any]): Compile-time values excluded from the
            public HUGR function ABI.

    Returns:
        list[ValueLike]: Runtime parameter values in block input order.
    """
    parameter_uuids = {
        value.uuid for name, value in block.parameters.items() if name not in bindings
    }
    return [
        value
        for value in block.input_values
        if value.uuid in parameter_uuids and not value.is_constant()
    ]


def _hugr_uint_type() -> Any:
    """Return the unsigned integer carrier shared with Quantinuum execution.

    Returns:
        Any: HUGR integer type with 64 bits.
    """
    from hugr.std.int import int_t

    return int_t(6)


def _hugr_uint_value(value: int) -> Any:
    """Encode an integer in the 64-bit HUGR carrier.

    Args:
        value (int): Integer reduced modulo 2**64.

    Returns:
        Any: HUGR two's-complement integer constant.
    """
    from hugr.std.int import IntVal

    unsigned = value % (1 << 64)
    signed = unsigned if unsigned < (1 << 63) else unsigned - (1 << 64)
    return IntVal(signed, width=6)


def _lower_type(value_type: ValueType) -> Any:
    """Map a scalar or packed-register Qamomile type to its HUGR counterpart.

    Args:
        value_type (ValueType): Qamomile semantic value type.

    Returns:
        Any: HUGR type object.

    Raises:
        EmitError: If the type has no HUGR lowering.
    """
    _, tys, _, _, _ = _require_hugr()
    if isinstance(value_type, QubitType):
        return tys.Qubit
    if isinstance(value_type, BitType):
        return tys.Bool
    if isinstance(value_type, FloatType):
        from hugr.std.float import FLOAT_T

        return FLOAT_T
    if isinstance(value_type, UIntType):
        return _hugr_uint_type()
    if isinstance(value_type, QUIntType):
        return tys.Tuple(*[tys.Qubit] * _qint_width(value_type))
    raise EmitError(f"Unsupported HUGR value type: {value_type.label()}")


def _qint_width(value_type: QUIntType) -> int:
    """Resolve a quantum integer width supported by the HUGR UInt carrier.

    Args:
        value_type (QUIntType): Quantum integer type after semantic preparation.

    Returns:
        int: Concrete width between zero and 64, inclusive.

    Raises:
        EmitError: If the width is unresolved or outside the supported range.
    """
    width = value_type.width
    if isinstance(width, Value):
        if not width.is_constant():
            raise EmitError("HUGR QInt requires a resolved bit width; supply bindings")
        width = width.get_const()
    if type(width) is not int or not 0 <= width <= 64:
        raise EmitError(
            f"HUGR QInt supports widths from 0 to 64 bits, got {width!r}; "
            "the HUGR UInt carrier is 64-bit"
        )
    return width


def _carrier_element_types(value: ValueLike) -> list[Any]:
    """Return the element types of a flat array or packed quantum integer.

    Args:
        value (ValueLike): Array or QInt represented by a list of wires.

    Returns:
        list[Any]: HUGR element types in carrier order.

    Raises:
        EmitError: If the carrier type or its width is unsupported.
    """
    if isinstance(value, ArrayValue):
        return [_lower_type(value.type)] * _array_size(value)
    if isinstance(value.type, QUIntType):
        _, tys, _, _, _ = _require_hugr()
        return [tys.Qubit] * _qint_width(value.type)
    raise EmitError("HUGR flat carrier requires an array or QInt")


def _dict_entries(value: DictValue) -> tuple[tuple[ValueLike, ValueLike], ...]:
    """Materialize the fixed entries of a bound dictionary ABI value.

    Args:
        value (DictValue): Explicit entries or compile-time bound dictionary.

    Returns:
        tuple[tuple[ValueLike, ValueLike], ...]: Stable key/value order.

    Raises:
        EmitError: If a bound payload has no supported classical carrier.
    """
    if value.entries:
        return value.entries
    return tuple(
        (_literal_value(key), _literal_value(item))
        for key, item in value.get_bound_data_items()
    )


def _literal_value(value: Any) -> ValueLike:
    """Represent a bound dictionary payload as a typed constant.

    Args:
        value (Any): Boolean, unsigned integer, float, or tuple payload.

    Returns:
        ValueLike: Typed constant carrier description.

    Raises:
        EmitError: If the payload is unsupported.
    """
    if isinstance(value, tuple):
        return TupleValue(
            name="", elements=tuple(_literal_value(item) for item in value)
        )
    if isinstance(value, bool):
        return Value(type=BitType(), name="").with_const(value)
    if isinstance(value, int):
        return Value(type=UIntType(), name="").with_const(value)
    if isinstance(value, float):
        return Value(type=FloatType(), name="").with_const(value)
    raise EmitError("HUGR dictionaries require numeric scalar or tuple payloads")


def _lower_value_type(value: ValueLike) -> Any:
    """Map a scalar or fixed-size array value to a HUGR carrier type.

    Args:
        value (ValueLike): Qamomile value including structural metadata.

    Returns:
        Any: Scalar type or fixed-length HUGR tuple type.
    """
    if isinstance(value, TupleValue):
        _, tys, _, _, _ = _require_hugr()
        return tys.Tuple(*[_lower_value_type(item) for item in value.elements])
    if isinstance(value, DictValue):
        _, tys, _, _, _ = _require_hugr()
        return tys.Tuple(
            *[
                tys.Tuple(_lower_value_type(key), _lower_value_type(item))
                for key, item in _dict_entries(value)
            ]
        )
    if isinstance(value, ArrayValue):
        _, tys, _, _, _ = _require_hugr()
        return tys.Tuple(*[_lower_type(value.type) for _ in range(_array_size(value))])
    return _lower_type(value.type)


def _array_size(value: ArrayValue) -> int:
    """Return the row-major size of a statically shaped array.

    Args:
        value (ArrayValue): Array value to inspect.

    Returns:
        int: Non-negative fixed size.

    Raises:
        EmitError: If any dimension is dynamic or negative.
    """
    if not value.shape or any(not dim.is_constant() for dim in value.shape):
        raise EmitError(f"HUGR array {value.name!r} requires static dimensions")
    dimensions = [int(dim.get_const()) for dim in value.shape]
    size = math.prod(dimensions)
    if any(dim < 0 for dim in dimensions):
        raise EmitError(f"HUGR array {value.name!r} has negative size")
    return size


def _load_classical_array(value: ArrayValue, concrete: Any, builder: Any) -> list[Any]:
    """Load fixed classical elements without inferring a lossy common dtype.

    Args:
        value (ArrayValue): Array declaring the element type and static shape.
        concrete (Any): Bound or initialized array contents.
        builder (Any): HUGR builder receiving scalar constants.

    Returns:
        list[Any]: Scalar wires in row-major element order.

    Raises:
        EmitError: If the size or any scalar constant is unsupported.
    """
    import numpy as np

    flat = np.asarray(concrete, dtype=object).reshape(-1)
    if flat.size != _array_size(value):
        raise EmitError("Bound HUGR array disagrees with its declared shape")
    return [
        builder.load(
            _constant_value(
                Value(type=value.type, name=value.name).with_const(
                    item.item() if isinstance(item, np.generic) else item
                )
            )
        )[0]
        for item in flat
    ]


def _lower_block(
    block: Block,
    builder: Any,
    functions: dict[CallableRef, Any],
    explicit_inputs: list[ValueLike] | None,
    bindings: Mapping[str, Any] | None = None,
) -> None:
    """Lower one Qamomile block into a HUGR function dataflow graph.

    Args:
        block (Block): Semantic callable body.
        builder (Any): ``hugr.build.Function`` receiving operations.
        functions (dict[CallableRef, Any]): Predeclared callable functions.
        explicit_inputs (list[ValueLike] | None): Input values corresponding to
            HUGR function ports. ``None`` uses every block input.
        bindings (Mapping[str, Any] | None): Compile-time entrypoint values
            keyed by public parameter name. Defaults to ``None``.

    Raises:
        EmitError: If an operation or value is unsupported or unresolved.
    """
    inputs = block.input_values if explicit_inputs is None else explicit_inputs
    environment: dict[str, Any] = {}
    for name, concrete in (bindings or {}).items():
        value = block.parameters.get(name)
        if value is None:
            continue
        if isinstance(value, ArrayValue):
            resolved = _load_classical_array(value, concrete, builder)
        elif isinstance(value.type, ObservableType):
            resolved = concrete
        else:
            scalar = cast(int | float | bool, concrete)
            [resolved] = builder.load(_constant_value(value.with_const(scalar)))
        environment[value.uuid] = resolved
        environment[f"__parameter__:{name}"] = resolved
    for value, wire in zip(inputs, builder.inputs(), strict=True):
        _unpack_input(value, wire, builder, environment)
        parameter_name = value.parameter_name() if isinstance(value, Value) else None
        if parameter_name is not None:
            environment[f"__parameter__:{parameter_name}"] = environment[value.uuid]
    live_qubits: dict[str, Any] = {}
    for value in inputs:
        if not value.type.is_quantum():
            continue
        if isinstance(value, ArrayValue) or isinstance(value.type, QUIntType):
            live_qubits.update(
                {
                    f"{value.uuid}:{index}": wire
                    for index, wire in enumerate(environment[value.uuid])
                }
            )
        else:
            live_qubits[value.uuid] = environment[value.uuid]

    for operation in block.operations:
        _lower_operation(operation, builder, environment, live_qubits, functions)

    outputs = []
    for value in block.output_values:
        outputs.append(_pack_value(value, environment, builder))

    output_qubits: set[str] = set()
    for value in block.output_values:
        if not value.type.is_quantum():
            continue
        if isinstance(value, ArrayValue) or isinstance(value.type, QUIntType):
            output_qubits.update(
                f"{value.uuid}:{index}" for index in range(len(environment[value.uuid]))
            )
        else:
            output_qubits.add(value.uuid)
    from tket_exts import quantum

    for uuid, wire in live_qubits.items():
        if uuid not in output_qubits:
            builder.add_op(quantum.qFree, wire)
    builder.set_outputs(*outputs)


def _unpack_input(
    value: ValueLike, wire: Any, builder: Any, environment: dict[str, Any]
) -> None:
    """Expose nested public input leaves in the target environment.

    Args:
        value (ValueLike): Public ABI value.
        wire (Any): Native HUGR input carrier.
        builder (Any): Function builder.
        environment (dict[str, Any]): UUID-to-wire mapping to populate.

    Raises:
        EmitError: If a carrier type or its static width is unsupported.
    """
    from hugr import ops

    if isinstance(value, ArrayValue) or isinstance(value.type, QUIntType):
        environment[value.uuid] = list(
            builder.add_op(ops.UnpackTuple(_carrier_element_types(value)), wire)
        )
    elif isinstance(value, TupleValue):
        children = list(
            builder.add_op(
                ops.UnpackTuple([_lower_value_type(item) for item in value.elements]),
                wire,
            )
        )
        for item, child in zip(value.elements, children, strict=True):
            _unpack_input(item, child, builder, environment)
        environment[value.uuid] = wire
    elif isinstance(value, DictValue):
        _, tys, _, _, _ = _require_hugr()
        pair_types = [
            tys.Tuple(_lower_value_type(key), _lower_value_type(item))
            for key, item in _dict_entries(value)
        ]
        pairs = list(builder.add_op(ops.UnpackTuple(pair_types), wire))
        for (key, item), pair in zip(_dict_entries(value), pairs, strict=True):
            left, right = builder.add_op(
                ops.UnpackTuple([_lower_value_type(key), _lower_value_type(item)]), pair
            )
            _unpack_input(key, left, builder, environment)
            _unpack_input(item, right, builder, environment)
        environment[value.uuid] = wire
    else:
        environment[value.uuid] = wire


def _pack_value(
    value: ValueLike,
    environment: dict[str, Any],
    builder: Any,
) -> Any:
    """Return a scalar wire or pack structured values into a HUGR tuple.

    Args:
        value (ValueLike): Value to materialize at a function boundary.
        environment (dict[str, Any]): UUID-to-wire mapping.
        builder (Any): HUGR dataflow builder.

    Returns:
        Any: Scalar or tuple wire.

    Raises:
        EmitError: If the value is unresolved or its carrier type or width is
            unsupported.
    """
    from hugr import ops

    if isinstance(value, TupleValue):
        elements = [_pack_value(item, environment, builder) for item in value.elements]
        [packed] = builder.add_op(
            ops.MakeTuple([_lower_value_type(item) for item in value.elements]),
            *elements,
        )
        return packed
    if isinstance(value, DictValue):
        pairs = []
        pair_types = []
        for key, item in _dict_entries(value):
            types = [_lower_value_type(key), _lower_value_type(item)]
            [pair] = builder.add_op(
                ops.MakeTuple(types),
                _pack_value(key, environment, builder),
                _pack_value(item, environment, builder),
            )
            pairs.append(pair)
            _, tys, _, _, _ = _require_hugr()
            pair_types.append(tys.Tuple(*types))
        [packed] = builder.add_op(ops.MakeTuple(pair_types), *pairs)
        return packed
    if value.uuid not in environment and not isinstance(value, ArrayValue):
        return _resolve_classical_argument(value, builder, environment)
    try:
        resolved = environment[value.uuid]
    except KeyError as error:
        raise EmitError(f"Unresolved HUGR value {value.name!r}") from error
    if not isinstance(value, ArrayValue) and not isinstance(value.type, QUIntType):
        return resolved
    from hugr import ops

    element_types = _carrier_element_types(value)
    [packed] = builder.add_op(ops.MakeTuple(element_types), *resolved)
    return packed


def _lower_operation(
    operation: Operation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    functions: dict[CallableRef, Any],
) -> None:
    """Lower one semantic operation into a HUGR function builder.

    Args:
        operation (Operation): Qamomile semantic operation.
        builder (Any): HUGR function or region builder.
        environment (dict[str, Any]): Qamomile UUID to HUGR wire mapping.
        live_qubits (dict[str, Any]): Current live quantum values.
        functions (dict[CallableRef, Any]): Predeclared HUGR functions.

    Raises:
        EmitError: If the operation has no direct program-graph lowering.
    """
    match operation:
        case GetCurrentShotOperation():
            import tket_exts

            from hugr import tys

            [wire] = builder.add_op(
                tket_exts.qsystem_utils()
                .get_op("GetCurrentShot")
                .instantiate(
                    concrete_signature=tys.FunctionType([], [_hugr_uint_type()])
                )
            )
            environment[operation.results[0].uuid] = wire
        case StoreArrayElementOperation():
            _lower_classical_store(operation, builder, environment)
        case CInitOperation():
            _lower_cinit(operation, builder, environment)
        case QInitOperation():
            _lower_qinit(operation, builder, environment, live_qubits)
        case GateOperation():
            _lower_gate(operation, builder, environment, live_qubits)
        case GlobalPhaseOperation():
            _lower_global_phase(operation.phase, builder, environment)
        case ControlledUOperation() | InverseBlockOperation():
            _lower_transformed_call(
                operation, builder, environment, live_qubits, functions
            )
        case MeasureQFixedOperation():
            _lower_measure_qfixed(operation, builder, environment, live_qubits)
        case MeasureQIntOperation():
            _lower_measure_qint(operation, builder, environment, live_qubits)
        case CastOperation():
            _lower_cast(operation, environment, live_qubits)
        case MeasureOperation() | MeasureVectorOperation():
            _lower_measure(operation, builder, environment, live_qubits)
        case ProjectOperation():
            _lower_project(operation, builder, environment, live_qubits)
        case ResetOperation():
            _lower_reset(operation, builder, environment, live_qubits)
        case PauliEvolveOp():
            _lower_pauli_evolution(operation, builder, environment, live_qubits)
        case InvokeOperation():
            _lower_call(operation, builder, environment, live_qubits, functions)
        case ForOperation():
            _lower_for(operation, builder, environment, live_qubits, functions)
        case IfOperation():
            _lower_if(operation, builder, environment, live_qubits, functions)
        case WhileOperation():
            _lower_while(operation, builder, environment, live_qubits, functions)
        case BinOp():
            _lower_binop(operation, builder, environment)
        case CompOp():
            _lower_compop(operation, builder, environment)
        case NotOp():
            from hugr.std.logic import Not

            [result] = builder.add(
                Not(
                    _resolve_classical_argument(
                        operation.operands[0], builder, environment
                    )
                )
            )
            environment[operation.results[0].uuid] = result
        case SliceArrayOperation():
            _lower_slice(operation, environment)
        case ReleaseSliceViewOperation():
            _lower_slice(operation, environment)
        case ReturnOperation():
            return
        case SelectOperation():
            _lower_select(operation, builder, environment, live_qubits)
        case _:
            raise EmitError(
                f"Unsupported direct HUGR lowering for "
                f"{type(operation).__name__}. Circuit segmentation is "
                f"intentionally not used for this target."
            )


def _lower_slice(
    operation: SliceArrayOperation | ReleaseSliceViewOperation,
    environment: dict[str, Any],
) -> None:
    """Alias a static borrow or publish its current wires back to the root.

    Args:
        operation (SliceArrayOperation | ReleaseSliceViewOperation): Borrow marker.
        environment (dict[str, Any]): Root arrays and scalar wires.

    Raises:
        EmitError: If the view or its physical root cannot be resolved.
    """
    release = isinstance(operation, ReleaseSliceViewOperation)
    values = operation.operands if release else operation.results
    if len(values) != 1 or not isinstance(values[0], ArrayValue):
        raise EmitError("HUGR slice requires one fixed-size array view")
    view = values[0]
    wires = []
    for index in range(_array_size(view)):
        address = resolve_root_array_index(view, index)
        if address is None:
            raise EmitError("HUGR slices require static physical indices")
        root, physical = address
        try:
            if release:
                environment[root.uuid][physical] = environment[view.uuid][index]
            else:
                wires.append(environment[root.uuid][physical])
        except (KeyError, IndexError, TypeError) as error:
            raise EmitError("HUGR slice has an unresolved physical root") from error
    if not release:
        environment[view.uuid] = wires


def _lower_for(
    operation: ForOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    functions: dict[CallableRef, Any],
) -> None:
    """Lower a for-loop with static unrolling or a native runtime TailLoop.

    Keep enclosing array versions immutable while threading current contents
    through each unrolled iteration. Scalar snapshots materialized for this
    loop stay local, so enclosing iterations can capture fresh values.

    Args:
        operation (ForOperation): Prepared loop operation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        live_qubits (dict[str, Any]): Live quantum mapping.
        functions (dict[CallableRef, Any]): Predeclared HUGR functions.

    Raises:
        EmitError: If runtime bounds or the step cannot be represented.
    """
    try:
        validate_region_args(operation)
    except ValueError as error:
        raise EmitError(str(error), operation="ForOperation") from error
    quantum_rebinds = _unsupported_quantum_rebinds(operation)
    if quantum_rebinds:
        names = ", ".join(rebind.var_name for rebind in quantum_rebinds)
        raise EmitError(
            "HUGR cannot lower loop-carried quantum resource rebinding "
            f"without explicit linear region slots ({names}).",
            operation="ForOperation",
        )
    residual_rebinds = [
        rebind
        for rebind in operation.loop_carried_rebinds
        if not rebind.before.type.is_quantum()
    ]
    array_carries = _static_classical_array_carries(operation)
    carried_array_ids = {initial.logical_id for initial, _ in array_carries}
    residual_rebinds = [
        rebind
        for rebind in residual_rebinds
        if not (
            isinstance(rebind.before, ArrayValue)
            and isinstance(rebind.after, ArrayValue)
            and rebind.before.logical_id == rebind.after.logical_id
            and rebind.before.logical_id in carried_array_ids
        )
    ]
    if residual_rebinds:
        names = ", ".join(rebind.var_name for rebind in residual_rebinds)
        raise EmitError(
            "HUGR cannot lower loop-carried classical values without explicit "
            f"region arguments ({names}).",
            operation="ForOperation",
        )
    if len(operation.operands) < 3:
        raise EmitError("HUGR for-loop requires start, stop, and step operands")
    if not all(value.is_constant() for value in operation.operands[:3]):
        _lower_runtime_for(
            operation,
            builder,
            environment,
            live_qubits,
            functions,
        )
        return
    start, stop, step = (int(value.get_const()) for value in operation.operands[:3])
    if step == 0:
        raise EmitError("HUGR for-loop step cannot be zero")
    loop_inputs = dict(environment)
    for capture in operation.captures:
        if (
            isinstance(capture, Value)
            and capture.parent_array is not None
            and not capture.type.is_quantum()
            and capture.uuid not in loop_inputs
        ):
            loop_inputs[capture.uuid] = _resolve_classical_argument(
                capture, builder, loop_inputs
            )
    captured_ids = _for_capture_ids(operation, loop_inputs)
    snapshot_ids = loop_inputs.keys() - environment.keys()
    loop_environment = dict(loop_inputs)
    carried = {
        region.block_arg.uuid: _resolve_classical_argument(
            region.init,
            builder,
            loop_inputs,
        )
        for region in operation.region_args
    }
    array_state = {
        initial.uuid: list(_resolve_classical_argument(initial, builder, loop_inputs))
        for initial, _ in array_carries
    }
    for index in range(start, stop, step):
        loop_environment.update(array_state)
        incoming_keys = set(live_qubits)
        if operation.loop_var_value is not None:
            [loop_wire] = builder.load(_hugr_uint_value(index))
            loop_environment[operation.loop_var_value.uuid] = loop_wire
            loop_environment[f"__index__:{operation.loop_var_value.uuid}"] = index
        loop_environment.update(carried)
        for nested in operation.operations:
            _lower_operation(
                nested,
                builder,
                loop_environment,
                live_qubits,
                functions,
            )
        array_state = {
            initial.uuid: list(
                _resolve_classical_argument(yielded, builder, loop_environment)
            )
            for initial, yielded in array_carries
        }
        carried = {
            region.block_arg.uuid: _resolve_classical_argument(
                region.yielded,
                builder,
                loop_environment,
            )
            for region in operation.region_args
        }
        _free_region_local_qubits(
            builder,
            live_qubits,
            incoming_keys,
            [
                *_flatten_environment_values(captured_ids, loop_environment),
                *carried.values(),
            ],
        )
    environment.update(
        (uuid, wire)
        for uuid, wire in loop_environment.items()
        if uuid not in array_state and uuid not in snapshot_ids
    )
    for initial, yielded in array_carries:
        environment[yielded.uuid] = array_state[initial.uuid]
    for region in operation.region_args:
        wire = carried[region.block_arg.uuid]
        environment[region.result.uuid] = wire
        if region.result.type.is_quantum():
            live_qubits.pop(region.init.uuid, None)
            live_qubits[region.result.uuid] = wire


def _static_classical_array_carries(
    operation: ForOperation,
) -> tuple[tuple[ArrayValue, ArrayValue], ...]:
    """Find persistent array stores that need routing through a static loop.

    Measured Bit arrays retain logical identity across Store SSA versions but
    do not use the frontend's scalar region-argument protocol. Route their
    current contents at target emission, as the host classical executor does.
    Explicit array region arguments already provide their own routing.

    Args:
        operation (ForOperation): Loop with body operations and optional carries.

    Returns:
        tuple[tuple[ArrayValue, ArrayValue], ...]: External initial array and
            final body version for each persistent classical array. Runtime
            loops and arrays allocated inside the body are excluded.
    """
    from qamomile.circuit.ir.dataflow import walk_operations

    if len(operation.operands) < 3 or not all(
        value.is_constant() for value in operation.operands[:3]
    ):
        return ()
    operations = list(walk_operations(operation.operations))
    produced = {value.uuid for op in operations for value in op.results}
    explicit = {region.init.logical_id for region in operation.region_args}
    initial_arrays: dict[str, ArrayValue] = {}
    final_arrays: dict[str, ArrayValue] = {}
    stored_ids = {
        op.array.logical_id
        for op in operations
        if isinstance(op, StoreArrayElementOperation)
    }
    for candidate in [
        *operation.captures,
        *(rebind.before for rebind in operation.loop_carried_rebinds),
    ]:
        if (
            isinstance(candidate, ArrayValue)
            and candidate.logical_id in stored_ids
            and candidate.logical_id not in explicit
            and candidate.uuid not in produced
        ):
            initial_arrays.setdefault(candidate.logical_id, candidate)
    for op in operations:
        if isinstance(op, StoreArrayElementOperation):
            array = op.array
            if array.uuid not in produced and array.logical_id not in explicit:
                initial_arrays.setdefault(array.logical_id, array)

    pending = [(op, False) for op in reversed(operation.operations)]
    while pending:
        op, visited = pending.pop()
        if isinstance(op, HasNestedOps) and not visited:
            pending.append((op, True))
            pending.extend(
                (nested, False)
                for nested in reversed(
                    [
                        child
                        for region in op.nested_regions()
                        for child in region.operations
                    ]
                )
            )
            continue
        for value in op.results:
            if isinstance(value, ArrayValue) and value.logical_id in initial_arrays:
                final_arrays[value.logical_id] = value
    return tuple(
        (initial, final_arrays[logical_id])
        for logical_id, initial in initial_arrays.items()
        if logical_id in final_arrays
    )


def _lower_runtime_for(
    operation: ForOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    functions: dict[CallableRef, Any],
) -> None:
    """Lower a runtime-bounded range to a native HUGR TailLoop.

    Args:
        operation (ForOperation): Loop with at least one runtime bound.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        live_qubits (dict[str, Any]): Live quantum mapping.
        functions (dict[CallableRef, Any]): Predeclared HUGR functions.

    Raises:
        EmitError: If the step is dynamic, zero, or a bound is unresolved.
    """
    start, stop, step = operation.operands[:3]
    if not step.is_constant():
        raise EmitError("HUGR runtime for-loop step must be compile-time constant")
    step_value = int(step.get_const())
    if step_value == 0:
        raise EmitError("HUGR for-loop step cannot be zero")

    start_wire = _integer_value_wire(start, builder, environment)
    stop_wire = _integer_value_wire(stop, builder, environment)
    captured_ids = _for_capture_ids(operation, environment)
    captured_wires = _flatten_environment_values(captured_ids, environment)
    captured_width = len(captured_wires)
    region_init_wires = [
        _resolve_classical_argument(region.init, builder, environment)
        for region in operation.region_args
    ]
    loop = builder.add_tail_loop(
        [],
        [start_wire, stop_wire, *captured_wires, *region_init_wires],
    )
    loop_inputs = loop.inputs()
    index_wire, current_stop = loop_inputs[:2]

    from hugr import ops, tys
    from hugr.std.int import INT_OPS_EXTENSION

    INT_T = _hugr_uint_type()

    comparison_name = "ilt_u" if step_value > 0 else "igt_u"
    comparison = INT_OPS_EXTENSION.get_op(comparison_name).instantiate(
        [tys.BoundedNatArg(6)],
        concrete_signature=tys.FunctionType([INT_T, INT_T], [tys.Bool]),
    )
    [condition] = loop.add_op(comparison, index_wire, current_stop)
    branch = loop.add_if(condition, *loop_inputs)
    branch_index, branch_stop, *branch_state = branch.inputs()
    branch_captured = branch_state[:captured_width]
    branch_region_args = branch_state[captured_width:]
    branch_environment = dict(environment)
    _bind_region_inputs(
        captured_ids,
        list(branch_captured),
        branch_environment,
    )
    branch_environment.update(
        zip(
            (region.block_arg.uuid for region in operation.region_args),
            branch_region_args,
            strict=True,
        )
    )
    if operation.loop_var_value is not None:
        branch_environment[operation.loop_var_value.uuid] = branch_index
    branch_live = dict(live_qubits)
    branch_parent_keys = set(branch_live)
    branch_region_keys = _rebind_captured_live_wires(
        captured_ids,
        environment,
        branch_environment,
        branch_live,
    )
    branch_protected_keys = branch_parent_keys - branch_region_keys
    for nested in operation.operations:
        _lower_operation(
            nested,
            branch,
            branch_environment,
            branch_live,
            functions,
        )

    [step_wire] = branch.load(_hugr_uint_value(step_value))
    addition = INT_OPS_EXTENSION.get_op("iadd").instantiate(
        [tys.BoundedNatArg(6)],
        concrete_signature=tys.FunctionType([INT_T, INT_T], [INT_T]),
    )
    [next_index] = branch.add_op(addition, branch_index, step_wire)
    control_type = tys.Sum([[], []])
    [continue_wire] = branch.add_op(ops.Tag(0, control_type))
    next_region_args = [
        _resolve_classical_argument(region.yielded, branch, branch_environment)
        for region in operation.region_args
    ]
    next_captured = _flatten_environment_values(captured_ids, branch_environment)
    _free_region_local_qubits(
        branch,
        branch_live,
        branch_protected_keys,
        [*next_captured, *next_region_args],
    )
    branch.set_outputs(
        continue_wire,
        next_index,
        branch_stop,
        *next_captured,
        *next_region_args,
    )

    false_branch = branch.add_else()
    [break_wire] = false_branch.add_op(ops.Tag(1, control_type))
    false_branch.set_outputs(break_wire, *false_branch.inputs())
    conditional_outputs = [
        branch.conditional_node.out(index)
        for index in range(3 + captured_width + len(operation.region_args))
    ]
    loop.set_loop_outputs(*conditional_outputs)

    loop_outputs = [
        loop.parent_node.out(index)
        for index in range(2 + captured_width + len(operation.region_args))
    ]
    origins = _quantum_origins(operation.operations, captured_ids)
    capture_outputs = loop_outputs[2 : 2 + captured_width]
    _publish_captured_outputs(
        captured_ids,
        capture_outputs,
        environment,
        live_qubits,
        origins,
    )
    region_outputs = loop_outputs[2 + captured_width :]
    for region, wire in zip(operation.region_args, region_outputs, strict=True):
        environment[region.result.uuid] = wire


def _integer_value_wire(
    value: Value,
    builder: Any,
    environment: dict[str, Any],
) -> Any:
    """Resolve or load an integer loop-bound wire.

    Args:
        value (Value): Constant or runtime UInt value.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.

    Returns:
        Any: HUGR integer wire.

    Raises:
        EmitError: If a runtime value is unresolved.
    """
    if value.is_constant():
        [wire] = builder.load(_hugr_uint_value(int(value.get_const())))
        return wire
    try:
        return environment[value.uuid]
    except KeyError as error:
        raise EmitError(f"Unresolved HUGR loop bound {value.name!r}") from error


def _for_capture_ids(
    operation: ForOperation,
    environment: dict[str, Any],
) -> list[str]:
    """Collect values captured by a runtime for-loop body.

    Args:
        operation (ForOperation): Runtime loop to inspect.
        environment (dict[str, Any]): Available parent-region wires.

    Returns:
        list[str]: Stable UUID order for captured values.
    """
    return _capture_environment_ids(operation.captures, environment)


def _lower_if(
    operation: IfOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    functions: dict[CallableRef, Any],
) -> None:
    """Lower an SSA-merging conditional to a native HUGR Conditional node.

    Preserve classical branch inputs as immutable snapshots. Only linear
    quantum array aliases follow the merged resource wires.

    Args:
        operation (IfOperation): Prepared conditional operation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        live_qubits (dict[str, Any]): Live quantum mapping.
        functions (dict[CallableRef, Any]): Predeclared HUGR functions.

    Raises:
        EmitError: If a branch yield is unresolved or a runtime branch merges
            a packed QInt register.
    """
    specialized = lower_compile_time_ifs_preserving_loop_conditions(
        Block(operations=[operation], output_values=list(operation.results)),
        {
            key.removeprefix("__index__:"): value
            for key, value in environment.items()
            if key.startswith("__index__:")
        },
    )
    unresolved = any(
        isinstance(nested, IfOperation) and nested.condition == operation.condition
        for nested in specialized.operations
    )
    if not unresolved:
        for nested in specialized.operations:
            _lower_operation(nested, builder, environment, live_qubits, functions)
        for result, selected in zip(
            operation.results, specialized.output_values, strict=True
        ):
            if result.type.is_quantum():
                _publish_transformed_result(
                    cast(Value, selected),
                    result,
                    _resolve_wire(cast(Value, selected), environment),
                    environment,
                    live_qubits,
                )
            else:
                environment[result.uuid] = _resolve_classical_argument(
                    cast(Value, selected), builder, environment
                )
        return
    if any(isinstance(value.type, QUIntType) for value in operation.results):
        raise EmitError(
            "HUGR runtime conditionals do not support QInt register merges",
            operation="IfOperation",
        )
    condition = _resolve_classical_argument(operation.condition, builder, environment)
    captured_ids = _branch_capture_ids(operation, environment)
    true_origins = _quantum_origins(operation.true_operations, captured_ids)
    false_origins = _quantum_origins(operation.false_operations, captured_ids)
    _validate_conditional_quantum_outputs(
        operation,
        true_origins,
        false_origins,
    )
    captured = _flatten_environment_values(captured_ids, environment)
    true_builder = builder.add_if(condition, *captured)
    true_environment = dict(environment)
    _bind_region_inputs(
        captured_ids,
        list(true_builder.inputs()),
        true_environment,
    )
    true_live = dict(live_qubits)
    true_parent_keys = set(true_live)
    true_region_keys = _rebind_captured_live_wires(
        captured_ids,
        environment,
        true_environment,
        true_live,
    )
    true_protected_keys = true_parent_keys - true_region_keys
    for nested in operation.true_operations:
        _lower_operation(
            nested,
            true_builder,
            true_environment,
            true_live,
            functions,
        )
    true_outputs = _flatten_region_yields(
        operation.true_yields, true_environment, "true", true_builder
    )
    _validate_live_quantum_yields(
        operation.true_yields,
        true_environment,
        true_live,
        "true",
    )
    _free_region_local_qubits(
        true_builder,
        true_live,
        true_protected_keys,
        true_outputs,
    )
    true_builder.set_outputs(*true_outputs)

    false_builder = true_builder.add_else()
    false_environment = dict(environment)
    _bind_region_inputs(
        captured_ids,
        list(false_builder.inputs()),
        false_environment,
    )
    false_live = dict(live_qubits)
    false_parent_keys = set(false_live)
    false_region_keys = _rebind_captured_live_wires(
        captured_ids,
        environment,
        false_environment,
        false_live,
    )
    false_protected_keys = false_parent_keys - false_region_keys
    for nested in operation.false_operations:
        _lower_operation(
            nested,
            false_builder,
            false_environment,
            false_live,
            functions,
        )
    false_outputs = _flatten_region_yields(
        operation.false_yields, false_environment, "false", false_builder
    )
    _validate_live_quantum_yields(
        operation.false_yields,
        false_environment,
        false_live,
        "false",
    )
    _free_region_local_qubits(
        false_builder,
        false_live,
        false_protected_keys,
        false_outputs,
    )
    false_builder.set_outputs(*false_outputs)

    output_count = sum(
        _array_size(result) if isinstance(result, ArrayValue) else 1
        for result in operation.results
    )
    outputs = [
        true_builder.conditional_node.out(index) for index in range(output_count)
    ]
    for key, wire in list(live_qubits.items()):
        if any(wire == captured_wire for captured_wire in captured):
            live_qubits.pop(key)
    output_index = 0
    for merge in operation.iter_merges():
        width = _array_size(merge.result) if isinstance(merge.result, ArrayValue) else 1
        result_wires = outputs[output_index : output_index + width]
        output_index += width
        if isinstance(merge.result, ArrayValue):
            common_origin = _common_quantum_origin(
                merge.true_value,
                merge.false_value,
                true_origins,
                false_origins,
            )
            if common_origin is not None:
                previous = _quantum_origin_value(common_origin, environment)
                _replace_environment_aliases(environment, previous, result_wires)
                _set_quantum_origin_value(common_origin, result_wires, environment)
            environment[merge.result.uuid] = result_wires
            for value in (merge.true_value, merge.false_value):
                if isinstance(value, ArrayValue) and value.type.is_quantum():
                    environment[value.uuid] = result_wires
            if merge.result.type.is_quantum():
                consumed_ids = {
                    merge.true_value.uuid,
                    merge.false_value.uuid,
                }
                if common_origin is not None:
                    consumed_ids.add(common_origin[0])
                for uuid in consumed_ids:
                    for index in range(width):
                        live_qubits.pop(f"{uuid}:{index}", None)
                for index, wire in enumerate(result_wires):
                    live_qubits[f"{merge.result.uuid}:{index}"] = wire
            continue
        [wire] = result_wires
        if merge.true_value.type.is_quantum():
            live_qubits.pop(merge.true_value.uuid, None)
        if merge.false_value.type.is_quantum():
            live_qubits.pop(merge.false_value.uuid, None)
        environment[merge.result.uuid] = wire
        if merge.result.type.is_quantum():
            live_qubits[merge.result.uuid] = wire
            common_origin = _common_quantum_origin(
                merge.true_value,
                merge.false_value,
                true_origins,
                false_origins,
            )
            if common_origin is not None:
                previous_wire = _quantum_origin_value(common_origin, environment)
                for uuid, candidate in list(environment.items()):
                    if not isinstance(candidate, list) and candidate == previous_wire:
                        environment[uuid] = wire
                _set_quantum_origin_value(common_origin, wire, environment)
                address = _array_address(merge.result, environment)
                if address is not None:
                    root_uuid, index = address
                    environment[root_uuid][index] = wire


def _common_quantum_origin(
    true_value: Value,
    false_value: Value,
    true_origins: dict[str, _QuantumOrigin],
    false_origins: dict[str, _QuantumOrigin],
) -> _QuantumOrigin | None:
    """Return the captured origin shared by two quantum branch yields.

    Args:
        true_value (Value): Value yielded by the true branch.
        false_value (Value): Value yielded by the false branch.
        true_origins (dict[str, _QuantumOrigin]): True-region provenance.
        false_origins (dict[str, _QuantumOrigin]): False-region provenance.

    Returns:
        _QuantumOrigin | None: Shared captured resource and optional array
            element index, or ``None`` when the branches diverge.
    """
    if not true_value.type.is_quantum() or not false_value.type.is_quantum():
        return None
    true_origin = _value_quantum_origin(true_value, true_origins)
    false_origin = _value_quantum_origin(false_value, false_origins)
    if true_origin is None or true_origin != false_origin:
        return None
    return true_origin


def _quantum_footprint(
    value: Value,
    origins: dict[str, _QuantumOrigin],
) -> _QuantumFootprint | None:
    """Resolve a quantum value to the captured physical slots it denotes.

    Args:
        value (Value): Quantum scalar, array, slice, or array element.
        origins (dict[str, _QuantumOrigin]): Value provenance for one region.

    Returns:
        _QuantumFootprint | None: Captured physical slots, or ``None`` when
            the value is body-local or its array region is dynamic.
    """
    origin = _value_quantum_origin(value, origins)
    if origin is None:
        return None
    root_uuid, index = origin
    if index is not None:
        return frozenset({origin})
    if not isinstance(value, ArrayValue):
        return frozenset({origin})
    region = array_physical_region(value)
    if region is None:
        return None
    return frozenset((root_uuid, element_index) for element_index in region[1])


def _intrinsic_quantum_footprint(value: Value) -> _QuantumFootprint:
    """Return a branch-local physical footprint without capture provenance.

    Args:
        value (Value): Quantum scalar, array, slice, or array element.

    Returns:
        _QuantumFootprint: Best-effort branch-local physical slots. Dynamic
            shapes and indices conservatively fall back to logical identity.
    """
    if isinstance(value, ArrayValue):
        region = array_physical_region(value)
        if region is not None:
            root_logical_id, indices = region
            return frozenset(
                (root_logical_id, element_index) for element_index in indices
            )
    elif value.parent_array is not None:
        address = resolve_root_qubit_address(value)
        if address is not None:
            array = value.parent_array
            while array.slice_of is not None:
                array = array.slice_of
            return frozenset({(array.logical_id, address[1])})
    return frozenset({(value.logical_id, None)})


def _validate_conditional_quantum_outputs(
    operation: IfOperation,
    true_origins: dict[str, _QuantumOrigin],
    false_origins: dict[str, _QuantumOrigin],
) -> None:
    """Reject conditional quantum output layouts this lowering cannot linearize.

    HUGR conditional ports must carry each physical qubit exactly once. Qamomile
    can express semantic aliases that either select a different resource per
    branch or expose one resource through multiple merge results. Supporting
    those shapes requires coalescing physical ports separately from semantic
    merge values; reject them until that remapping exists instead of emitting
    an invalid graph.

    Args:
        operation (IfOperation): Conditional whose merge outputs are checked.
        true_origins (dict[str, _QuantumOrigin]): True-region provenance.
        false_origins (dict[str, _QuantumOrigin]): False-region provenance.

    Raises:
        EmitError: If resource selection diverges across branches or one branch
            yields an overlapping linear footprint more than once.
    """
    seen_true: set[_QuantumOrigin] = set()
    seen_false: set[_QuantumOrigin] = set()
    known_true: set[_QuantumOrigin] = set()
    known_false: set[_QuantumOrigin] = set()
    for merge in operation.iter_merges():
        if not merge.result.type.is_quantum():
            continue
        true_footprint = _quantum_footprint(merge.true_value, true_origins)
        false_footprint = _quantum_footprint(merge.false_value, false_origins)
        if true_footprint is not None:
            known_true.update(true_footprint)
        if false_footprint is not None:
            known_false.update(false_footprint)
        for value, footprint, seen in (
            (merge.true_value, true_footprint, seen_true),
            (merge.false_value, false_footprint, seen_false),
        ):
            branch_footprint = footprint or _intrinsic_quantum_footprint(value)
            if not branch_footprint.isdisjoint(seen):
                raise EmitError(
                    "HUGR conditional yields the same linear quantum "
                    "resource through multiple merge outputs",
                    operation="IfOperation",
                )
            seen.update(branch_footprint)
    if (known_true or known_false) and known_true != known_false:
        raise EmitError(
            "HUGR cannot lower data-dependent quantum resource selection "
            "without explicit linear merge ports",
            operation="IfOperation",
        )


def _value_quantum_origin(
    value: Value,
    origins: dict[str, _QuantumOrigin],
) -> _QuantumOrigin | None:
    """Resolve a quantum value's captured origin, including array elements.

    Args:
        value (Value): Quantum scalar, array, or array element.
        origins (dict[str, _QuantumOrigin]): Known value provenance.

    Returns:
        _QuantumOrigin | None: Captured UUID and optional element index.
    """
    origin = origins.get(value.uuid)
    if origin is not None:
        return origin
    if isinstance(value, ArrayValue):
        root_uuid = _array_root_uuid(value)
        return origins.get(root_uuid) if root_uuid is not None else None
    address = resolve_root_qubit_address(value)
    if address is None:
        return None
    root_uuid, index = address
    root_origin = origins.get(root_uuid)
    if root_origin is None or root_origin[1] is not None:
        return None
    return root_origin[0], index


def _quantum_origin_value(
    origin: _QuantumOrigin,
    environment: dict[str, Any],
) -> Any:
    """Resolve a whole captured value or one captured array element.

    Args:
        origin (_QuantumOrigin): Captured UUID and optional element index.
        environment (dict[str, Any]): Active HUGR value environment.

    Returns:
        Any: Whole scalar/array value or selected element wire.

    Raises:
        EmitError: If the recorded origin does not match its environment shape.
    """
    uuid, index = origin
    resolved = environment[uuid]
    if index is None:
        return resolved
    if not isinstance(resolved, list) or index >= len(resolved):
        raise EmitError("HUGR quantum provenance has an invalid array element")
    return resolved[index]


def _set_quantum_origin_value(
    origin: _QuantumOrigin,
    replacement: Any,
    environment: dict[str, Any],
) -> None:
    """Advance a whole captured value or one captured array element.

    Args:
        origin (_QuantumOrigin): Captured UUID and optional element index.
        replacement (Any): Replacement wire or flattened array.
        environment (dict[str, Any]): Active HUGR value environment.

    Raises:
        EmitError: If the recorded origin does not match its environment shape.
    """
    uuid, index = origin
    if index is None:
        environment[uuid] = replacement
        return
    resolved = environment[uuid]
    if isinstance(replacement, list) or not isinstance(resolved, list):
        raise EmitError("HUGR quantum provenance changed an array element shape")
    if index >= len(resolved):
        raise EmitError("HUGR quantum provenance has an invalid array element")
    resolved[index] = replacement


def _quantum_origins(
    operations: list[Operation],
    input_ids: list[str],
) -> dict[str, _QuantumOrigin]:
    """Trace quantum result values back to captured region inputs.

    Args:
        operations (list[Operation]): Region operations in execution order.
        input_ids (list[str]): UUIDs of values captured from the parent region.

    Returns:
        dict[str, _QuantumOrigin]: Quantum value UUID to captured resource and
            optional array-element index.
    """

    def trace_region(
        nested_operations: list[Operation],
        incoming: dict[str, _QuantumOrigin],
    ) -> dict[str, _QuantumOrigin]:
        """Propagate captured quantum origins through one nested region.

        Args:
            nested_operations (list[Operation]): Region operations in execution
                order.
            incoming (dict[str, _QuantumOrigin]): Quantum origins visible at
                the region entry.

        Returns:
            dict[str, _QuantumOrigin]: Quantum origins visible at the region
                exit.
        """
        current = dict(incoming)
        for operation in nested_operations:
            if isinstance(operation, IfOperation):
                true_origins = trace_region(operation.true_operations, current)
                false_origins = trace_region(operation.false_operations, current)
                for merge in operation.iter_merges():
                    common_origin = _common_quantum_origin(
                        merge.true_value,
                        merge.false_value,
                        true_origins,
                        false_origins,
                    )
                    if common_origin is not None:
                        current[merge.result.uuid] = common_origin
                continue
            if isinstance(operation, (ForOperation, WhileOperation)):
                # Frontend loop bodies are traced once. Their final quantum
                # handles can therefore escape as post-loop references even
                # when the loop operation has no explicit quantum result.
                current.update(trace_region(operation.operations, current))
                for region in operation.region_args:
                    init_origin = _value_quantum_origin(region.init, current)
                    yielded_origin = _value_quantum_origin(region.yielded, current)
                    if init_origin is not None and init_origin == yielded_origin:
                        current[region.result.uuid] = init_origin
                continue
            quantum_operands = [
                value for value in operation.operands if value.type.is_quantum()
            ]
            quantum_results = [
                value for value in operation.results if value.type.is_quantum()
            ]
            parent_array_origins: dict[str, _QuantumOrigin | None] = {}
            for index, result in enumerate(quantum_results):
                operand = next(
                    (
                        candidate
                        for candidate in quantum_operands
                        if candidate.logical_id == result.logical_id
                    ),
                    None,
                )
                if (
                    operand is None
                    and not isinstance(operation, InvokeOperation)
                    and index < len(quantum_operands)
                ):
                    operand = quantum_operands[index]
                if operand is None:
                    continue
                origin = _value_quantum_origin(operand, current)
                if origin is not None:
                    current[result.uuid] = origin
                    address = resolve_root_qubit_address(result)
                    if address is None:
                        continue
                    result_root, result_index = address
                    candidate = (origin[0], None) if origin[1] == result_index else None
                    if result_root not in parent_array_origins:
                        parent_array_origins[result_root] = candidate
                    elif parent_array_origins[result_root] != candidate:
                        parent_array_origins[result_root] = None
            for result_root, origin in parent_array_origins.items():
                if origin is not None:
                    current[result_root] = origin
        return current

    return trace_region(operations, {uuid: (uuid, None) for uuid in input_ids})


def _unsupported_quantum_rebinds(
    operation: ForOperation | WhileOperation,
) -> list[LoopCarriedRebind]:
    """Find loop rebinds that change the underlying quantum resource.

    Quantum SSA UUIDs and logical IDs can both change across gates, calls, and
    structured merges. Trace each body result back to the physical value that
    entered the loop instead of treating either identifier as resource
    identity.

    Args:
        operation (ForOperation | WhileOperation): Loop whose trace-time
            rebind records should be classified.

    Returns:
        list[LoopCarriedRebind]: Quantum rebinds whose outgoing value cannot be
            proven to have the same captured origin as the incoming value.
    """
    rebinds = [
        rebind
        for rebind in operation.loop_carried_rebinds
        if rebind.before.type.is_quantum()
    ]
    input_ids: list[str] = []
    for rebind in rebinds:
        before = cast(Value, rebind.before)
        input_id = _array_root_uuid(before) or before.uuid
        if input_id not in input_ids:
            input_ids.append(input_id)
    origins = _quantum_origins(operation.operations, input_ids)
    unsupported: list[LoopCarriedRebind] = []
    for rebind in rebinds:
        before = _quantum_footprint(cast(Value, rebind.before), origins)
        after = _quantum_footprint(cast(Value, rebind.after), origins)
        if before is None or before != after:
            unsupported.append(rebind)
    return unsupported


def _lower_while(
    operation: WhileOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    functions: dict[CallableRef, Any],
) -> None:
    """Lower measurement-controlled repetition to a native HUGR TailLoop.

    Args:
        operation (WhileOperation): Measurement-backed Qamomile while loop.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        live_qubits (dict[str, Any]): Live quantum mapping.
        functions (dict[CallableRef, Any]): Predeclared HUGR functions.

    Raises:
        EmitError: If the condition or a captured body value is unresolved,
            or if a region argument is array-valued.
    """
    try:
        validate_region_args(operation)
    except ValueError as error:
        raise EmitError(str(error), operation="WhileOperation") from error
    array_region_args = [
        region.var_name
        for region in operation.region_args
        if any(
            isinstance(value, ArrayValue)
            for value in (
                region.init,
                region.block_arg,
                region.yielded,
                region.result,
            )
        )
    ]
    if array_region_args:
        raise EmitError(
            "HUGR while loops do not support array-valued region arguments "
            f"({', '.join(array_region_args)}); array state must be flattened "
            "across TailLoop ports before lowering.",
            operation="WhileOperation",
        )
    quantum_rebinds = _unsupported_quantum_rebinds(operation)
    unsupported_rebinds = []
    for rebind in operation.loop_carried_rebinds:
        if rebind.before.type.is_quantum():
            continue
        if (
            len(operation.operands) >= 2
            and rebind.before.uuid == operation.operands[0].uuid
            and rebind.after.uuid == operation.operands[1].uuid
        ):
            continue
        unsupported_rebinds.append(rebind)
    if quantum_rebinds:
        names = ", ".join(rebind.var_name for rebind in quantum_rebinds)
        raise EmitError(
            "HUGR cannot lower loop-carried quantum resource rebinding in a "
            f"while loop without explicit linear region slots ({names}).",
            operation="WhileOperation",
        )
    if unsupported_rebinds:
        names = [rebind.var_name for rebind in unsupported_rebinds]
        raise EmitError(
            "HUGR cannot lower loop-carried classical values in a while loop "
            f"without explicit region arguments ({', '.join(names)}).",
            operation="WhileOperation",
        )
    if not operation.operands:
        raise EmitError("HUGR while loop requires a condition operand")
    condition = operation.operands[0]
    condition_wire = _resolve_wire(condition, environment)

    captured_ids = _loop_capture_ids(operation, environment)
    captured_wires = _flatten_environment_values(captured_ids, environment)
    captured_width = len(captured_wires)
    region_init_wires = [
        _resolve_classical_argument(region.init, builder, environment)
        for region in operation.region_args
    ]
    loop = builder.add_tail_loop(
        [],
        [condition_wire, *captured_wires, *region_init_wires],
    )
    loop_inputs = loop.inputs()
    current_condition, *current_state = loop_inputs
    current_captured = current_state[:captured_width]
    current_region_args = current_state[captured_width:]
    loop_environment = dict(environment)
    loop_environment[condition.uuid] = current_condition
    _bind_region_inputs(captured_ids, current_captured, loop_environment)
    loop_environment.update(
        zip(
            (region.block_arg.uuid for region in operation.region_args),
            current_region_args,
            strict=True,
        )
    )

    branch = loop.add_if(current_condition, *loop_inputs)
    branch_condition, *branch_state = branch.inputs()
    branch_captured = branch_state[:captured_width]
    branch_region_args = branch_state[captured_width:]
    true_environment = dict(loop_environment)
    true_environment[condition.uuid] = branch_condition
    _bind_region_inputs(captured_ids, branch_captured, true_environment)
    true_environment.update(
        zip(
            (region.block_arg.uuid for region in operation.region_args),
            branch_region_args,
            strict=True,
        )
    )
    true_live = dict(live_qubits)
    true_parent_keys = set(true_live)
    true_region_keys = _rebind_captured_live_wires(
        captured_ids,
        environment,
        true_environment,
        true_live,
    )
    true_protected_keys = true_parent_keys - true_region_keys
    for nested in operation.operations:
        _lower_operation(nested, branch, true_environment, true_live, functions)

    if len(operation.operands) > 1:
        updated_condition = operation.operands[1]
        next_condition = _resolve_wire(updated_condition, true_environment)
    else:
        next_condition = branch_condition
    from hugr import ops, tys

    control_type = tys.Sum([[], []])
    [continue_wire] = branch.add_op(ops.Tag(0, control_type))
    _validate_live_quantum_yields(
        [value for value in operation.captures if isinstance(value, Value)],
        true_environment,
        true_live,
        "while",
        operation_name="WhileOperation",
    )
    next_captured = _flatten_environment_values(captured_ids, true_environment)
    next_region_args = [
        _resolve_classical_argument(region.yielded, branch, true_environment)
        for region in operation.region_args
    ]
    _free_region_local_qubits(
        branch,
        true_live,
        true_protected_keys,
        [*next_captured, *next_region_args],
    )
    branch.set_outputs(
        continue_wire,
        next_condition,
        *next_captured,
        *next_region_args,
    )

    false_branch = branch.add_else()
    [break_wire] = false_branch.add_op(ops.Tag(1, control_type))
    false_branch.set_outputs(break_wire, *false_branch.inputs())

    conditional_outputs = [
        branch.conditional_node.out(index)
        for index in range(2 + captured_width + len(operation.region_args))
    ]
    loop.set_loop_outputs(*conditional_outputs)
    loop_outputs = [
        loop.parent_node.out(index)
        for index in range(1 + captured_width + len(operation.region_args))
    ]
    final_condition, *final_state = loop_outputs
    capture_outputs = final_state[:captured_width]
    origins = _quantum_origins(operation.operations, captured_ids)
    _publish_captured_outputs(
        captured_ids,
        capture_outputs,
        environment,
        live_qubits,
        origins,
    )
    if len(operation.operands) > 1:
        environment[operation.operands[1].uuid] = final_condition
    region_outputs = final_state[captured_width:]
    for region, wire in zip(operation.region_args, region_outputs, strict=True):
        environment[region.result.uuid] = wire


def _loop_capture_ids(
    operation: WhileOperation,
    environment: dict[str, Any],
) -> list[str]:
    """Collect values that cross a while-loop region boundary.

    Args:
        operation (WhileOperation): While loop to inspect.
        environment (dict[str, Any]): Available parent-region wires.

    Returns:
        list[str]: Stable UUID order for TailLoop carried values.
    """
    return _capture_environment_ids(
        operation.captures,
        environment,
        excluded={operation.operands[0].uuid},
    )


def _branch_capture_ids(
    operation: IfOperation,
    environment: dict[str, Any],
) -> list[str]:
    """Collect outer values captured by either conditional branch.

    Args:
        operation (IfOperation): Conditional to inspect.
        environment (dict[str, Any]): Available outer wires.

    Returns:
        list[str]: Stable UUID order for HUGR conditional inputs.
    """
    captures = [*operation.true_captures, *operation.false_captures]
    return _capture_environment_ids(captures, environment)


def _capture_environment_ids(
    captures: list[ValueBase] | tuple[ValueBase, ...],
    environment: dict[str, Any],
    excluded: set[str] | None = None,
) -> list[str]:
    """Resolve declared semantic captures to parent-environment entries.

    Args:
        captures (list[ValueBase] | tuple[ValueBase, ...]): Explicit region
            captures in semantic first-use order.
        environment (dict[str, Any]): Available parent-region wires.
        excluded (set[str] | None): UUIDs carried by dedicated region state
            rather than generic captures. Defaults to ``None``.

    Returns:
        list[str]: Environment UUIDs in declared capture order, preserving
            materialized classical scalars and sharing linear root carriers.

    Raises:
        EmitError: If a non-constant declared capture has no parent-region
            environment entry.
    """
    result: list[str] = []
    seen: set[str] = set()
    excluded_ids = excluded or set()
    declared_ids = {value.uuid for value in captures}
    for value in captures:
        if value.uuid in excluded_ids or value.is_constant():
            continue
        if isinstance(value, ArrayValue) and value.get_const_array() is not None:
            continue
        environment_id = value.uuid if value.uuid in environment else None
        if isinstance(value, Value):
            root_uuid = _array_root_uuid(value)
            if (
                value.type.is_quantum()
                and root_uuid is not None
                and root_uuid in environment
                and root_uuid in declared_ids
            ):
                # A whole-array capture subsumes element aliases of the same
                # linear resource. Resolve them all to the root even when the
                # element appears first in semantic capture order.
                environment_id = root_uuid
            elif (
                environment_id is None
                and root_uuid is not None
                and root_uuid in environment
            ):
                environment_id = root_uuid
        if environment_id is None:
            raise EmitError(
                "Explicit region capture is unavailable in the parent HUGR "
                f"environment ({value.name or value.uuid})."
            )
        if environment_id not in seen:
            result.append(environment_id)
            seen.add(environment_id)
    return result


def _flatten_environment_values(
    value_ids: list[str],
    environment: dict[str, Any],
) -> list[Any]:
    """Flatten scalar and fixed-array environment values into region wires.

    Args:
        value_ids (list[str]): Environment UUIDs in stable capture order.
        environment (dict[str, Any]): UUID-to-wire or UUID-to-wire-list mapping.

    Returns:
        list[Any]: Scalar HUGR wires suitable for a region boundary.
    """
    wires: list[Any] = []
    for uuid in value_ids:
        value = environment[uuid]
        wires.extend(value if isinstance(value, list) else [value])
    return wires


def _free_region_local_qubits(
    builder: Any,
    live_qubits: dict[str, Any],
    protected_parent_keys: set[str],
    output_wires: list[Any],
) -> None:
    """Free live quantum wires created in a nested region but not yielded.

    Args:
        builder (Any): HUGR region builder receiving ``qFree`` operations.
        live_qubits (dict[str, Any]): Region-local live-resource mapping.
        protected_parent_keys (set[str]): Parent-owned live-resource keys that
            did not cross into this region and therefore cannot be freed here.
        output_wires (list[Any]): Region outputs that must remain live.
    """
    from tket_exts import quantum

    protected = list(output_wires)
    protected.extend(
        wire for key, wire in live_qubits.items() if key in protected_parent_keys
    )
    freed: list[Any] = []
    for key, wire in list(live_qubits.items()):
        if key in protected_parent_keys or any(wire == output for output in protected):
            continue
        live_qubits.pop(key)
        if any(wire == previous for previous in freed):
            continue
        builder.add_op(quantum.qFree, wire)
        freed.append(wire)


def _bind_region_inputs(
    value_ids: list[str],
    inputs: list[Any],
    environment: dict[str, Any],
) -> None:
    """Bind flattened region inputs back to scalar and fixed-array values.

    Args:
        value_ids (list[str]): Captured UUIDs in stable order.
        inputs (list[Any]): Flattened HUGR region input wires.
        environment (dict[str, Any]): Parent-shaped environment to update.

    Raises:
        EmitError: If the flattened input arity does not match the environment.
    """
    offset = 0
    for uuid in value_ids:
        previous = environment[uuid]
        width = len(previous) if isinstance(previous, list) else 1
        replacement = inputs[offset : offset + width]
        if len(replacement) != width:
            raise EmitError("HUGR region input arity mismatch")
        resolved = replacement if isinstance(previous, list) else replacement[0]
        _replace_environment_aliases(environment, previous, resolved)
        environment[uuid] = resolved
        offset += width
    if offset != len(inputs):
        raise EmitError("HUGR region input arity mismatch")


def _rebind_captured_live_wires(
    value_ids: list[str],
    parent_environment: dict[str, Any],
    region_environment: dict[str, Any],
    live_qubits: dict[str, Any],
) -> set[str]:
    """Point region live-resource entries at their conditional input wires.

    ``live_qubits`` is copied from the parent so its keys retain semantic
    resource identity, while a HUGR region receives fresh wire handles for the
    captured values. Keeping the parent handles would make a destructive
    branch operation appear live through the old wire and hide invalid quantum
    yields.

    Args:
        value_ids (list[str]): Captured values in region-port order.
        parent_environment (dict[str, Any]): Parent UUID-to-wire mapping.
        region_environment (dict[str, Any]): Region mapping after input binding.
        live_qubits (dict[str, Any]): Mutable region live-resource mapping.

    Returns:
        set[str]: Live-resource keys rebound to region-owned input wires.
    """
    parent_wires = _flatten_environment_values(value_ids, parent_environment)
    region_wires = _flatten_environment_values(value_ids, region_environment)
    rebound_keys: set[str] = set()
    for key, candidate in list(live_qubits.items()):
        for parent_wire, region_wire in zip(
            parent_wires,
            region_wires,
            strict=True,
        ):
            if candidate == parent_wire:
                live_qubits[key] = region_wire
                rebound_keys.add(key)
                break
    return rebound_keys


def _validate_live_quantum_yields(
    values: list[Value],
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    branch: str,
    *,
    operation_name: str = "IfOperation",
) -> None:
    """Reject branch yields that reuse a destructively consumed qubit.

    Frontend branch bookkeeping may retain a whole-array identity merge even
    when one of its elements was measured in the branch. HUGR linear wires
    cannot be both consumed by ``measure`` and yielded from the Conditional;
    detecting the stale yield here produces a target-level diagnostic instead
    of leaking a native validator error.

    Args:
        values (list[Value]): Semantic values yielded by one branch.
        environment (dict[str, Any]): Region UUID-to-wire mapping.
        live_qubits (dict[str, Any]): Live quantum wires after branch lowering.
        branch (str): Branch name used in the diagnostic.
        operation_name (str): Semantic operation used in diagnostics. Defaults
            to ``"IfOperation"``.

    Raises:
        EmitError: If a quantum yield no longer denotes a live branch wire.
    """
    live_wires = list(live_qubits.values())
    quantum_values = [value for value in values if value.type.is_quantum()]
    yielded_wires = _flatten_region_yields(quantum_values, environment, branch)
    if all(
        any(wire == live_wire for live_wire in live_wires) for wire in yielded_wires
    ):
        return
    raise EmitError(
        f"HUGR {operation_name} cannot yield a quantum resource after it was "
        f"destructively consumed in the {branch} region",
        operation=operation_name,
    )


def _publish_captured_outputs(
    value_ids: list[str],
    outputs: list[Any],
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    origins: dict[str, _QuantumOrigin] | None = None,
) -> None:
    """Publish flattened loop outputs back into the parent environment.

    Args:
        value_ids (list[str]): Captured parent UUIDs in stable order.
        outputs (list[Any]): Flattened TailLoop output wires.
        environment (dict[str, Any]): Parent environment to update.
        live_qubits (dict[str, Any]): Parent linear-qubit mapping to update.
        origins (dict[str, _QuantumOrigin] | None): Body quantum result UUID
            to captured resource and optional element index. Defaults to no
            result aliases.

    Raises:
        EmitError: If output arity disagrees with the captured value shapes.
    """
    replacements = {uuid: environment[uuid] for uuid in value_ids}
    _bind_region_inputs(value_ids, outputs, replacements)
    result_origins = origins or {}
    for uuid in value_ids:
        previous = environment[uuid]
        replacement = replacements[uuid]
        _replace_environment_aliases(environment, previous, replacement)
        environment[uuid] = replacement
        result_origins_for_capture = [
            (result_uuid, index)
            for result_uuid, (origin_uuid, index) in result_origins.items()
            if origin_uuid == uuid
        ]
        for result_uuid, index in result_origins_for_capture:
            if index is None:
                environment[result_uuid] = replacement
            elif isinstance(replacement, list) and index < len(replacement):
                environment[result_uuid] = replacement[index]
            else:
                raise EmitError("HUGR loop result has invalid array provenance")
        whole_result_ids = [
            result_uuid
            for result_uuid, index in result_origins_for_capture
            if index is None
        ]
        live_result = whole_result_ids[-1] if whole_result_ids else uuid
        if isinstance(replacement, list):
            was_live = any(
                f"{uuid}:{index}" in live_qubits for index in range(len(replacement))
            )
            for index in range(len(replacement)):
                live_qubits.pop(f"{uuid}:{index}", None)
            if was_live:
                live_qubits.update(
                    {
                        f"{live_result}:{index}": wire
                        for index, wire in enumerate(replacement)
                    }
                )
        elif uuid in live_qubits:
            live_qubits.pop(uuid)
            live_qubits[live_result] = replacement


def _replace_environment_aliases(
    environment: dict[str, Any],
    previous: Any,
    replacement: Any,
) -> None:
    """Advance aliases that point at one captured loop value.

    Args:
        environment (dict[str, Any]): UUID and stable-name environment.
        previous (Any): Scalar wire or flattened array before the loop.
        replacement (Any): Matching scalar wire or flattened array after it.

    Raises:
        EmitError: If array replacement widths differ.
    """
    if isinstance(previous, list):
        if not isinstance(replacement, list) or len(previous) != len(replacement):
            raise EmitError("HUGR loop capture changed array width")
        for alias, candidate in list(environment.items()):
            if candidate is previous:
                environment[alias] = replacement
                continue
            if isinstance(candidate, list):
                continue
            for old_wire, new_wire in zip(previous, replacement, strict=True):
                if candidate == old_wire:
                    environment[alias] = new_wire
                    break
        return
    if isinstance(replacement, list):
        raise EmitError("HUGR loop capture changed scalar width")
    for alias, candidate in list(environment.items()):
        if isinstance(candidate, list):
            for index, wire in enumerate(candidate):
                if wire == previous:
                    candidate[index] = replacement
        elif candidate == previous:
            environment[alias] = replacement


def _flatten_region_yields(
    values: list[Value],
    environment: dict[str, Any],
    branch: str,
    builder: Any = None,
) -> list[Any]:
    """Flatten scalar and fixed-array region yields into HUGR wires.

    Args:
        values (list[Value]): Semantic values yielded by a region.
        environment (dict[str, Any]): Region-local value environment.
        branch (str): Region name used in diagnostics.
        builder (Any): Region builder for classical element selection; defaults to None.

    Returns:
        list[Any]: Flattened HUGR output wires.

    Raises:
        EmitError: If a yielded value is unresolved.
    """
    wires: list[Any] = []
    for value in values:
        resolved = (
            _resolve_classical_argument(value, builder, environment)
            if builder is not None and not value.type.is_quantum()
            else _require_wire(value, environment, branch)
        )
        wires.extend(resolved if isinstance(resolved, list) else [resolved])
    return wires


def _require_wire(
    value: Value,
    environment: dict[str, Any],
    branch: str,
) -> Any:
    """Return a resolved conditional yield wire.

    Args:
        value (Value): Branch yield value.
        environment (dict[str, Any]): Branch-local environment.
        branch (str): Branch name for diagnostics.

    Returns:
        Any: Resolved HUGR wire.

    Raises:
        EmitError: If the yield is unresolved.
    """
    try:
        return _resolve_wire(value, environment)
    except EmitError as error:
        raise EmitError(
            f"HUGR {branch} branch yield {value.name!r} is unresolved"
        ) from error


def _lower_cinit(
    operation: CInitOperation,
    builder: Any,
    environment: dict[str, Any],
) -> None:
    """Lower scalar constants while preserving pre-mapped parameters.

    Args:
        operation (CInitOperation): Classical initialization operation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping to update.

    Raises:
        EmitError: If an unbound non-parameter scalar reaches lowering.
    """
    for result in operation.results:
        if result.uuid in environment:
            continue
        if isinstance(result, ArrayValue):
            concrete = result.get_const_array()
            if concrete is not None:
                environment[result.uuid] = _load_classical_array(
                    result, concrete, builder
                )
                continue
            elements = result.get_element_uuids()
            if elements and len(elements) == _array_size(result):
                try:
                    environment[result.uuid] = [environment[uuid] for uuid in elements]
                except KeyError as error:
                    raise EmitError(
                        "HUGR array initializer has an unresolved element"
                    ) from error
                continue
            raise EmitError(
                "HUGR array initializer requires concrete or computed elements"
            )
        if not result.is_constant():
            raise EmitError(f"Unresolved HUGR classical value {result.name!r}")
        [wire] = builder.load(_constant_value(result))
        environment[result.uuid] = wire


def _constant_value(value: Value) -> Any:
    """Convert a constant Qamomile scalar to a HUGR value object.

    Args:
        value (Value): Constant scalar value.

    Returns:
        Any: HUGR value object.

    Raises:
        EmitError: If ``value`` is non-constant or has an unsupported type.
    """
    _, _, val, _, _ = _require_hugr()
    if not value.is_constant():
        raise EmitError(f"Value {value.name!r} is not constant")
    concrete = value.get_const()
    if isinstance(value.type, BitType):
        return val.TRUE if bool(concrete) else val.FALSE
    if isinstance(value.type, FloatType):
        from hugr.std.float import FloatVal

        assert concrete is not None
        number = float(concrete)
        if not math.isfinite(number):
            raise EmitError("HUGR Float constants must be finite")
        return FloatVal(number)
    if isinstance(value.type, UIntType):
        integer = int(concrete)
        if not 0 <= integer < (1 << 64):
            raise EmitError("HUGR UInt constants must be in [0, 2**64)")
        return _hugr_uint_value(integer)
    raise EmitError(f"Unsupported HUGR constant type: {value.type.label()}")


def _lower_qinit(
    operation: QInitOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
) -> None:
    """Lower scalar qubit allocation.

    Args:
        operation (QInitOperation): Qubit initialization operation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping to update.
        live_qubits (dict[str, Any]): Live quantum mapping to update.

    Raises:
        EmitError: If vector allocation reaches the scalar lowering path.
    """
    from tket_exts import quantum

    for result in operation.results:
        if isinstance(result, ArrayValue):
            wires = []
            for index in range(_array_size(result)):
                [wire] = builder.add_op(quantum.qAlloc)
                wires.append(wire)
                live_qubits[f"{result.uuid}:{index}"] = wire
            environment[result.uuid] = wires
        else:
            [wire] = builder.add_op(quantum.qAlloc)
            environment[result.uuid] = wire
            live_qubits[result.uuid] = wire


def _resolve_wire(value: Value, environment: dict[str, Any]) -> Any:
    """Resolve a scalar or statically indexed array-element wire.

    Args:
        value (Value): Qamomile value to resolve.
        environment (dict[str, Any]): UUID-to-wire mapping.

    Returns:
        Any: HUGR wire.

    Raises:
        EmitError: If the value or its static array address is unresolved.
    """
    if value.uuid in environment:
        return environment[value.uuid]
    address = _array_address(value, environment)
    if address is not None:
        root_uuid, index = address
        try:
            return environment[root_uuid][index]
        except (KeyError, IndexError) as error:
            raise EmitError(f"Unresolved HUGR array element {value.name!r}") from error
    if value.type.is_quantum() and value.parent_array is not None:
        raise EmitError(
            "HUGR cannot lower dynamic quantum array indexing without an "
            "explicit linear array operation"
        )
    raise EmitError(f"Unresolved HUGR value {value.name!r}")


def _resolve_classical_argument(
    value: Value,
    builder: Any,
    environment: dict[str, Any],
) -> Any:
    """Resolve a classical call argument as a wire or compile-time object.

    Args:
        value (Value): Actual classical call operand.
        builder (Any): HUGR dataflow builder used to load scalar constants.
        environment (dict[str, Any]): Parent environment including stable
            public-parameter aliases.

    Returns:
        Any: HUGR scalar wire or a compile-time semantic object such as a
        Hamiltonian.

    Raises:
        EmitError: If the argument has no constant, UUID, or parameter-name
            resolution.
    """
    if isinstance(value, (TupleValue, DictValue)):
        return _pack_value(value, environment, builder)
    if value.uuid in environment:
        return environment[value.uuid]
    if isinstance(value, ArrayValue) and value.get_const_array() is not None:
        _lower_cinit(CInitOperation(results=[value]), builder, environment)
        return environment[value.uuid]
    address = _array_address(value, environment)
    if address is not None:
        root_uuid, index = address
        try:
            return environment[root_uuid][index]
        except (KeyError, IndexError) as error:
            raise EmitError(
                f"Unresolved HUGR classical array element {value.name!r}"
            ) from error
    if value.parent_array is not None and not value.type.is_quantum():
        return _lower_dynamic_classical_element(value, builder, environment)
    parameter_name = value.parameter_name()
    if parameter_name is not None:
        alias = f"__parameter__:{parameter_name}"
        if alias in environment:
            return environment[alias]
    if value.is_constant():
        [wire] = builder.load(_constant_value(value))
        return wire
    raise EmitError(f"Unresolved HUGR classical argument {value.name!r}")


def _lower_dynamic_classical_element(
    value: Value, builder: Any, environment: dict[str, Any]
) -> Any:
    """Select a classical vector element through bounded forward branches.

    Args:
        value (Value): Scalar element of a fixed classical vector.
        builder (Any): Current HUGR dataflow builder.
        environment (dict[str, Any]): Available scalar and array wires.

    Returns:
        Any: Selected scalar wire.

    Raises:
        EmitError: If the vector, index, or element type cannot be resolved.
    """
    array = value.parent_array
    if array is None or len(value.element_indices) != 1 or array.slice_of is not None:
        raise EmitError("HUGR runtime classical indexing requires an unsliced Vector")
    if not isinstance(value.type, (BitType, UIntType, FloatType)):
        raise EmitError("HUGR runtime indexing supports Bit, UInt, and Float elements")
    if array.uuid not in environment and array.get_const_array() is not None:
        _lower_cinit(CInitOperation(results=[array]), builder, environment)
    elements = environment.get(array.uuid)
    if not isinstance(elements, list) or not elements:
        raise EmitError("HUGR runtime classical indexing requires a resolved Vector")
    index = _resolve_classical_argument(value.element_indices[0], builder, environment)
    return _select_classical_element(builder, index, elements, _lower_type(value.type))


def _select_classical_element(
    builder: Any, index: Any, elements: list[Any], element_type: Any
) -> Any:
    """Select a scalar with explicit bounds failure and forward-only branching.

    Args:
        builder (Any): HUGR dataflow builder receiving the selection.
        index (Any): Runtime UInt wire.
        elements (list[Any]): Fixed classical vector carrier wires.
        element_type (Any): Common HUGR element type.

    Returns:
        Any: Selected element; an out-of-range execution panics instead.
    """
    from hugr import tys, val
    from hugr.std.int import INT_OPS_EXTENSION
    from hugr.std.prelude import PRELUDE_EXTENSION

    [size] = builder.load(_hugr_uint_value(len(elements)))
    compare = INT_OPS_EXTENSION.get_op("ilt_u").instantiate(
        list(_hugr_uint_type().args),
        concrete_signature=tys.FunctionType([_hugr_uint_type()] * 2, [tys.Bool]),
    )
    [in_bounds] = builder.add_op(compare, index, size)
    valid = builder.add_if(in_bounds, index, *elements)
    if element_type in (tys.Bool, _hugr_uint_type()):
        valid.conditional_node.metadata["qamomile.classical_selection.v1"] = 1
    selected = _select_in_bounds(valid, valid.inputs()[0], list(valid.inputs()[1:]), 0)
    valid.set_outputs(selected)
    invalid = valid.add_else()
    error_type = PRELUDE_EXTENSION.types["error"].instantiate([])
    [error] = invalid.load(
        val.Extension(
            "ConstError",
            typ=error_type,
            val={
                "signal": 1,
                "message": "Qamomile classical Vector index out of range",
            },
        )
    )
    panic = PRELUDE_EXTENSION.get_op("panic").instantiate(
        [tys.ListArg([]), tys.ListArg([tys.TypeTypeArg(element_type)])],
        concrete_signature=tys.FunctionType([error_type], [element_type]),
    )
    [failed] = invalid.add_op(panic, error)
    invalid.set_outputs(failed)
    return valid.conditional_node[0]


def _select_in_bounds(
    builder: Any, index: Any, elements: list[Any], offset: int
) -> Any:
    """Build a balanced selection tree for an already checked classical index.

    Args:
        builder (Any): HUGR builder for this selection region.
        index (Any): Original runtime UInt index.
        elements (list[Any]): Nonempty contiguous subset of vector wires.
        offset (int): Position of this subset's first element.

    Returns:
        Any: Selected scalar wire.
    """
    from hugr import tys
    from hugr.std.int import INT_OPS_EXTENSION

    if len(elements) == 1:
        return elements[0]
    middle = len(elements) // 2
    [split] = builder.load(_hugr_uint_value(offset + middle))
    compare = INT_OPS_EXTENSION.get_op("ilt_u").instantiate(
        list(_hugr_uint_type().args),
        concrete_signature=tys.FunctionType([_hugr_uint_type()] * 2, [tys.Bool]),
    )
    [left] = builder.add_op(compare, index, split)
    branch = builder.add_if(left, index, *elements)
    inputs = list(branch.inputs())
    branch.set_outputs(
        _select_in_bounds(branch, inputs[0], inputs[1 : middle + 1], offset)
    )
    other = branch.add_else()
    inputs = list(other.inputs())
    other.set_outputs(
        _select_in_bounds(other, inputs[0], inputs[middle + 1 :], offset + middle)
    )
    return branch.conditional_node[0]


def _lower_classical_store(
    operation: StoreArrayElementOperation, builder: Any, environment: dict[str, Any]
) -> None:
    """Publish an SSA classical vector update at a statically resolved index.

    Args:
        operation (StoreArrayElementOperation): Source vector and replacement.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): Value wires to update.

    Raises:
        EmitError: If the vector or index is unresolved or outside its shape.
    """
    if len(operation.index_values) != 1:
        raise EmitError("HUGR classical stores currently require a Vector")
    value = operation.index_values[0]
    index = (
        value.get_const()
        if value.is_constant()
        else environment.get(f"__index__:{value.uuid}")
    )
    source = environment.get(operation.array.uuid)
    if (
        not isinstance(index, int)
        or not isinstance(source, list)
        or not 0 <= index < len(source)
    ):
        raise EmitError("HUGR classical stores require an in-range static index")
    updated = list(source)
    updated[index] = _resolve_classical_argument(
        operation.stored_value, builder, environment
    )
    environment[operation.results[0].uuid] = updated


def _array_address(
    value: Value,
    environment: dict[str, Any],
) -> tuple[str, int] | None:
    """Resolve a constant or statically unrolled array-element address.

    Args:
        value (Value): Potential array-element value.
        environment (dict[str, Any]): Environment containing loop indices.

    Returns:
        tuple[str, int] | None: Root array UUID and element index.
    """
    if value.parent_array is not None and len(value.element_indices) > 1:
        array = value.parent_array
        if len(value.element_indices) != len(array.shape):
            return None
        flat = 0
        for index_value, dimension in zip(
            value.element_indices, array.shape, strict=True
        ):
            index = (
                index_value.get_const()
                if index_value.is_constant()
                else environment.get(f"__index__:{index_value.uuid}")
            )
            if not isinstance(index, int) or not dimension.is_constant():
                return None
            size = int(dimension.get_const())
            if index < 0 or index >= size:
                raise EmitError("HUGR array index is outside its declared dimension")
            flat = flat * size + index
        return array.uuid, flat
    address = resolve_root_qubit_address(value)
    if address is not None:
        return address
    if value.parent_array is None or len(value.element_indices) != 1:
        return None
    index_value = value.element_indices[0]
    key = f"__index__:{index_value.uuid}"
    if key not in environment:
        return None
    resolved = resolve_root_array_index(value.parent_array, int(environment[key]))
    if resolved is None:
        return None
    root, index = resolved
    return root.uuid, index


def _array_root_uuid(value: Value) -> str | None:
    """Return an array value or element's root UUID without resolving indices.

    Capture analysis only needs to know which parent-region array crosses a
    nested region boundary. Unlike physical element lookup, it must also work
    while a nested loop index is not bound yet.

    Args:
        value (Value): Potential array or array-element value.

    Returns:
        str | None: Root array UUID, or ``None`` for a scalar value.
    """
    array = value if isinstance(value, ArrayValue) else value.parent_array
    if array is None:
        return None
    while array.slice_of is not None:
        array = array.slice_of
    return array.uuid


def _quantum_key(value: Value, environment: dict[str, Any]) -> str:
    """Return the live-resource key for a scalar or array element.

    Args:
        value (Value): Quantum value.
        environment (dict[str, Any]): Environment containing loop indices.

    Returns:
        str: Stable live-resource key.
    """
    address = _array_address(value, environment)
    if address is None:
        return value.uuid
    return f"{address[0]}:{address[1]}"


def _replace_quantum_results(
    operands: list[Value],
    results: list[Value],
    wires: list[Any],
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
) -> None:
    """Advance Qamomile quantum SSA values to produced HUGR wires.

    Args:
        operands (list[Value]): Consumed quantum values.
        results (list[Value]): Produced quantum values.
        wires (list[Any]): HUGR output wires corresponding to ``results``.
        environment (dict[str, Any]): UUID-to-wire mapping to update.
        live_qubits (dict[str, Any]): Live quantum mapping to update.

    Raises:
        EmitError: If result and wire arities differ.
    """
    if len(results) != len(wires):
        raise EmitError("HUGR quantum result arity mismatch")
    previous_wires = [_resolve_wire(operand, environment) for operand in operands]
    for key, wire in list(live_qubits.items()):
        if any(wire == previous for previous in previous_wires):
            live_qubits.pop(key)
    for operand, result, wire in zip(operands, results, wires, strict=True):
        environment[result.uuid] = wire
        key = _quantum_key(result, environment)
        live_qubits[key] = wire
        address = _array_address(result, environment)
        if address is not None:
            root_uuid, index = address
            if root_uuid not in environment:
                source_address = _array_address(operand, environment)
                if source_address is None or source_address[0] not in environment:
                    raise EmitError(
                        f"Cannot reconstruct HUGR array result {result.name!r}"
                    )
                environment[root_uuid] = list(environment[source_address[0]])
            environment[root_uuid][index] = wire
    # Static loop bodies reuse operand UUIDs, and reconstructed array versions
    # can coexist with their captured root aliases. Advance every identity that
    # carries the consumed physical wire so later operations and region outputs
    # cannot reconnect a stale linear wire.
    for operand, wire, previous in zip(operands, wires, previous_wires, strict=True):
        _replace_environment_aliases(environment, previous, wire)
        if operand.parent_array is None:
            environment[operand.uuid] = wire


def _lower_gate(
    operation: GateOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    inverse: bool = False,
) -> None:
    """Lower a primitive gate through TKET's HUGR extensions.

    Args:
        operation (GateOperation): Qamomile gate operation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        live_qubits (dict[str, Any]): Live quantum mapping.
        inverse (bool): Whether to emit the adjoint primitive. Defaults to
            false.

    Raises:
        EmitError: If vector operands or an unknown gate reach lowering.
    """
    from tket_exts import qsystem, quantum

    operands = operation.qubit_operands
    gate_type = operation.gate_type
    if gate_type is None:
        raise EmitError("HUGR gate operation has no gate type")
    if inverse:
        gate_type = {
            GateOperationType.S: GateOperationType.SDG,
            GateOperationType.SDG: GateOperationType.S,
            GateOperationType.T: GateOperationType.TDG,
            GateOperationType.TDG: GateOperationType.T,
        }.get(gate_type, gate_type)
    if any(isinstance(value, ArrayValue) for value in operands):
        if (
            len(operands) != 1
            or len(operation.results) != 1
            or not isinstance(operands[0], ArrayValue)
            or not isinstance(operation.results[0], ArrayValue)
            or gate_type
            not in {
                GateOperationType.H,
                GateOperationType.X,
                GateOperationType.Y,
                GateOperationType.Z,
                GateOperationType.S,
                GateOperationType.SDG,
                GateOperationType.T,
                GateOperationType.TDG,
            }
        ):
            raise EmitError("HUGR supports only unary broadcast array gates")
        source = environment[operands[0].uuid]
        fixed_array = {
            GateOperationType.H: quantum.H,
            GateOperationType.X: quantum.X,
            GateOperationType.Y: quantum.Y,
            GateOperationType.Z: quantum.Z,
            GateOperationType.S: quantum.S,
            GateOperationType.SDG: quantum.Sdg,
            GateOperationType.T: quantum.T,
            GateOperationType.TDG: quantum.Tdg,
        }
        outputs = [builder.add_op(fixed_array[gate_type], wire)[0] for wire in source]
        environment[operation.results[0].uuid] = outputs
        environment[operands[0].uuid] = outputs
        for index, wire in enumerate(outputs):
            live_qubits.pop(f"{operands[0].uuid}:{index}", None)
            live_qubits[f"{operation.results[0].uuid}:{index}"] = wire
        return
    qubits = [_resolve_wire(value, environment) for value in operands]
    fixed = {
        GateOperationType.H: quantum.H,
        GateOperationType.X: quantum.X,
        GateOperationType.Y: quantum.Y,
        GateOperationType.Z: quantum.Z,
        GateOperationType.S: quantum.S,
        GateOperationType.SDG: quantum.Sdg,
        GateOperationType.T: quantum.T,
        GateOperationType.TDG: quantum.Tdg,
        GateOperationType.CX: quantum.CX,
        GateOperationType.CZ: quantum.CZ,
        GateOperationType.TOFFOLI: quantum.toffoli,
    }
    if gate_type in fixed:
        outputs = list(builder.add_op(fixed[gate_type], *qubits))
    elif gate_type in {
        GateOperationType.RX,
        GateOperationType.RY,
        GateOperationType.RZ,
    }:
        assert operation.theta is not None
        rotation = _rotation_wire(
            builder,
            operation.theta,
            environment,
            scale=-1.0 if inverse else 1.0,
        )
        rotation_op = {
            GateOperationType.RX: quantum.Rx,
            GateOperationType.RY: quantum.Ry,
            GateOperationType.RZ: quantum.Rz,
        }[gate_type]
        outputs = list(builder.add_op(rotation_op, qubits[0], rotation))
    elif gate_type is GateOperationType.P:
        assert operation.theta is not None
        outputs = _lower_phase_on_controls(
            operation.theta,
            builder,
            environment,
            qubits,
            direction=-1.0 if inverse else 1.0,
        )
    elif gate_type is GateOperationType.SWAP:
        left, right = qubits
        left, right = builder.add_op(quantum.CX, left, right)
        right, left = builder.add_op(quantum.CX, right, left)
        left, right = builder.add_op(quantum.CX, left, right)
        outputs = [left, right]
    elif gate_type is GateOperationType.RZZ:
        assert operation.theta is not None
        radians = _angle_wire(
            builder,
            operation.theta,
            environment,
            scale=-1.0 if inverse else 1.0,
        )
        outputs = list(builder.add_op(qsystem.ZZPhase, *qubits, radians))
    elif gate_type is GateOperationType.CP:
        assert operation.theta is not None
        outputs = _lower_phase_on_controls(
            operation.theta,
            builder,
            environment,
            qubits,
            direction=-1.0 if inverse else 1.0,
        )
    else:
        raise EmitError(f"Unsupported HUGR gate: {gate_type}")
    _replace_quantum_results(
        operands,
        operation.results,
        outputs,
        environment,
        live_qubits,
    )


def _rotation_wire(
    builder: Any,
    theta: Value,
    environment: dict[str, Any],
    scale: float = 1.0,
) -> Any:
    """Convert a radian-valued Qamomile angle to TKET's rotation type.

    Args:
        builder (Any): HUGR dataflow builder.
        theta (Value): Constant or runtime radian-valued angle.
        environment (dict[str, Any]): UUID-to-wire mapping.
        scale (float): Additional numeric scale before conversion. Defaults
            to one.

    Returns:
        Any: HUGR wire of ``tket.rotation.rotation`` type.

    Raises:
        EmitError: If a runtime theta wire is unresolved.
    """
    from tket_exts import rotation

    halfturns = _angle_wire(builder, theta, environment, scale, unit=math.pi)
    [result] = builder.add_op(rotation.from_halfturns_unchecked, halfturns)
    return result


def _angle_wire(
    builder: Any,
    theta: Value,
    environment: dict[str, Any],
    scale: float,
    *,
    unit: float = 1.0,
) -> Any:
    """Emit a scaled floating-point angle in the gate's units.

    Args:
        builder (Any): HUGR dataflow builder.
        theta (Value): Angle in radians.
        environment (dict[str, Any]): UUID-to-wire mapping.
        scale (float): Multiplier applied to the angle.
        unit (float): Radians per unit, one for radians or pi for half-turns.

    Returns:
        Any: HUGR float64 wire.

    Raises:
        EmitError: If the angle is unresolved or a constant is non-finite.
    """
    from hugr.std.float import FLOAT_OPS_EXTENSION, FloatVal

    if theta.is_constant():
        concrete = theta.get_const()
        assert concrete is not None
        angle = float(concrete) * scale / unit
        if not math.isfinite(angle):
            raise EmitError("HUGR constant rotation angles must be finite")
        [wire] = builder.load(FloatVal(angle))
        return wire

    wire = _resolve_classical_argument(theta, builder, environment)
    if isinstance(theta.type, UIntType):
        from hugr import tys
        from hugr.std.float import FLOAT_T
        from hugr.std.int import CONVERSIONS_EXTENSION

        uint = _hugr_uint_type()
        convert = CONVERSIONS_EXTENSION.get_op("convert_u").instantiate(
            list(uint.args), concrete_signature=tys.FunctionType([uint], [FLOAT_T])
        )
        [wire] = builder.add_op(convert, wire)
    if scale != 1.0 or unit != 1.0:
        [factor] = builder.load(FloatVal(scale / unit))
        multiply = FLOAT_OPS_EXTENSION.get_op("fmul").instantiate()
        [wire] = builder.add_op(multiply, wire, factor)
    return wire


def _lower_global_phase(
    phase: Value,
    builder: Any,
    environment: dict[str, Any],
    scale: float = 1.0,
) -> None:
    """Emit a native zero-qubit TKET global-phase operation.

    Args:
        phase (Value): Radian-valued phase angle.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        scale (float): Numeric factor applied before emission. Defaults to
            one.
    """
    import tket_exts

    rotation = _rotation_wire(builder, phase, environment, scale=scale)
    operation = tket_exts.global_phase().get_op("global_phase").instantiate()
    builder.add_op(operation, rotation)


def _lower_phase_on_controls(
    phase: Value,
    builder: Any,
    environment: dict[str, Any],
    controls: list[Any],
    direction: float = 1.0,
) -> list[Any]:
    """Emit an exact phase conditioned on any positive control width.

    A one-wire projector phase is ``P(θ) = exp(iθ/2) Rz(θ)``. With two
    wires, ``CP(θ) = exp(iθ/4) Rz(θ/2) CRz(θ)``. Keeping both decompositions
    here prevents the zero-qubit factor from diverging between primitive and
    transformed-call lowering. Wider projectors compute the conjunction of the
    first ``n - 1`` controls onto ``n - 2`` clean ancillas, apply the two-wire
    phase with the last original control, and uncompute the conjunction before
    freeing every ancilla.

    Args:
        phase (Value): Radian-valued phase angle.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        controls (list[Any]): Existing coherent control wires. At least one is
            required.
        direction (float): Positive for the phase and negative for its
            inverse. Defaults to one.

    Returns:
        list[Any]: Updated linear control wires.

    Raises:
        EmitError: If no control wire is supplied.
    """
    from tket_exts import quantum

    if len(controls) == 1:
        _lower_global_phase(
            phase,
            builder,
            environment,
            scale=0.5 * direction,
        )
        rotation = _rotation_wire(
            builder,
            phase,
            environment,
            scale=direction,
        )
        [control] = builder.add_op(quantum.Rz, controls[0], rotation)
        return [control]
    if len(controls) == 2:
        _lower_global_phase(
            phase,
            builder,
            environment,
            scale=0.25 * direction,
        )
        half = _rotation_wire(
            builder,
            phase,
            environment,
            scale=0.5 * direction,
        )
        [left] = builder.add_op(quantum.Rz, controls[0], half)
        full = _rotation_wire(
            builder,
            phase,
            environment,
            scale=direction,
        )
        left, right = builder.add_op(quantum.CRz, left, controls[1], full)
        return [left, right]
    if not controls:
        raise EmitError(
            "HUGR controlled phase synthesis requires at least one control",
            operation="GlobalPhaseOperation",
        )

    updated, ancillas = _compute_control_conjunction(builder, controls[:-1])
    ancillas[-1], last = _lower_phase_on_controls(
        phase, builder, environment, [ancillas[-1], controls[-1]], direction
    )
    return [*_uncompute_control_conjunction(builder, updated, ancillas), last]


def _compute_control_conjunction(
    builder: Any, controls: list[Any]
) -> tuple[list[Any], list[Any]]:
    """Compute the all-ones predicate onto a clean ancilla ladder.

    Args:
        builder (Any): HUGR dataflow builder.
        controls (list[Any]): At least two coherent control wires.

    Returns:
        tuple[list[Any], list[Any]]: Updated controls and clean ancilla ladder,
            whose final wire holds the conjunction.
    """
    from tket_exts import quantum

    updated = list(controls)
    ancillas = [builder.add_op(quantum.qAlloc)[0] for _ in controls[1:]]
    updated[0], updated[1], ancillas[0] = builder.add_op(
        quantum.toffoli, updated[0], updated[1], ancillas[0]
    )
    for index in range(2, len(updated)):
        updated[index], ancillas[index - 2], ancillas[index - 1] = builder.add_op(
            quantum.toffoli, updated[index], ancillas[index - 2], ancillas[index - 1]
        )
    return updated, ancillas


def _uncompute_control_conjunction(
    builder: Any, controls: list[Any], ancillas: list[Any]
) -> list[Any]:
    """Uncompute and free a conjunction ladder after its controlled operation.

    Args:
        builder (Any): HUGR dataflow builder.
        controls (list[Any]): Updated coherent controls used by the ladder.
        ancillas (list[Any]): Current ladder wires in computation order.

    Returns:
        list[Any]: Restored coherent controls.
    """
    from tket_exts import quantum

    updated = list(controls)
    for index in range(len(updated) - 1, 1, -1):
        updated[index], ancillas[index - 2], ancillas[index - 1] = builder.add_op(
            quantum.toffoli, updated[index], ancillas[index - 2], ancillas[index - 1]
        )
    updated[0], updated[1], ancillas[0] = builder.add_op(
        quantum.toffoli, updated[0], updated[1], ancillas[0]
    )
    for ancilla in ancillas:
        builder.add_op(quantum.qFree, ancilla)
    return updated


def _lower_pauli_evolution(
    operation: PauliEvolveOp,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    *,
    inverse: bool = False,
) -> None:
    """Lower Pauli evolution at the HUGR target boundary.

    HUGR's installed TKET extension has no whole-Hamiltonian evolution node,
    so each Pauli term is lowered here, after the semantic operation has
    survived every shared compiler stage.

    Args:
        operation (PauliEvolveOp): Bound Pauli evolution operation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping to update.
        live_qubits (dict[str, Any]): Live quantum mapping to update.
        inverse (bool): Whether to emit the adjoint evolution. Defaults to
            ``False``.

    Raises:
        EmitError: If the Hamiltonian is unbound, the qubit operand is not a
            fixed vector, or a Pauli term addresses outside the register.
    """
    from tket_exts import qsystem, quantum

    import qamomile.observable as qm_o

    qubit_operand = operation.qubits
    result = operation.evolved_qubits
    source = result if inverse else qubit_operand
    destination = qubit_operand if inverse else result
    if not isinstance(source, ArrayValue) or not isinstance(destination, ArrayValue):
        raise EmitError("HUGR Pauli evolution requires a fixed qubit vector")
    if source.uuid not in environment:
        raise EmitError("HUGR Pauli evolution cannot resolve its qubit vector")
    hamiltonian = (
        cast(Any, operation.observable.get_const())
        if operation.observable.is_constant()
        else environment.get(operation.observable.uuid)
    )
    if hamiltonian is None:
        raise EmitError("HUGR Pauli evolution requires a bound Hamiltonian")
    if not isinstance(hamiltonian, qm_o.Hamiltonian):
        raise EmitError("HUGR Pauli evolution binding is not a Hamiltonian")
    _validate_pauli_evolution_hamiltonian(hamiltonian)

    qubits = list(environment[source.uuid])
    direction = -1.0 if inverse else 1.0
    constant_value = float(hamiltonian.constant.real)
    if constant_value:
        _lower_global_phase(
            operation.gamma,
            builder,
            environment,
            scale=-direction * constant_value,
        )
    for operators, coefficient in hamiltonian:
        if not operators or is_close_zero(abs(coefficient)):
            continue
        selected_indices = [item.index for item in operators]
        if any(index < 0 or index >= len(qubits) for index in selected_indices):
            raise EmitError("HUGR Pauli term addresses outside the qubit vector")
        selected = [qubits[index] for index in selected_indices]
        for item_index, (item, wire) in enumerate(
            zip(operators, selected, strict=True)
        ):
            if item.pauli is qm_o.Pauli.X:
                [wire] = builder.add_op(quantum.H, wire)
            elif item.pauli is qm_o.Pauli.Y:
                [wire] = builder.add_op(quantum.Sdg, wire)
                [wire] = builder.add_op(quantum.H, wire)
            selected[item_index] = wire
        scale = direction * 2.0 * float(coefficient.real)
        if len(selected) == 2:
            radians = _angle_wire(builder, operation.gamma, environment, scale)
            selected = list(builder.add_op(qsystem.ZZPhase, *selected, radians))
        else:
            for index in range(len(selected) - 1):
                selected[index], selected[index + 1] = builder.add_op(
                    quantum.CX, selected[index], selected[index + 1]
                )
            rotation = _rotation_wire(builder, operation.gamma, environment, scale)
            [selected[-1]] = builder.add_op(quantum.Rz, selected[-1], rotation)
            for index in range(len(selected) - 2, -1, -1):
                selected[index], selected[index + 1] = builder.add_op(
                    quantum.CX, selected[index], selected[index + 1]
                )
        for item_index in range(len(operators) - 1, -1, -1):
            item = operators[item_index]
            wire = selected[item_index]
            if item.pauli is qm_o.Pauli.X:
                [wire] = builder.add_op(quantum.H, wire)
            elif item.pauli is qm_o.Pauli.Y:
                [wire] = builder.add_op(quantum.H, wire)
                [wire] = builder.add_op(quantum.S, wire)
            qubits[item.index] = wire

    environment[source.uuid] = qubits
    environment[destination.uuid] = qubits
    for index in range(len(qubits)):
        live_qubits.pop(f"{source.uuid}:{index}", None)
        live_qubits[f"{destination.uuid}:{index}"] = qubits[index]


def _lower_measure(
    operation: MeasureOperation | MeasureVectorOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
) -> None:
    """Lower destructive Qamomile measurement and retire every physical alias.

    Args:
        operation (MeasureOperation | MeasureVectorOperation): Measurement
            operation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping to update.
        live_qubits (dict[str, Any]): Live quantum mapping to update.

    Raises:
        EmitError: If an array measurement has no array result or an operand
            wire cannot be resolved.
    """
    operand = operation.operands[0]
    is_array = isinstance(operand, ArrayValue)
    if is_array and not isinstance(operation.results[0], ArrayValue):
        raise EmitError("HUGR vector measurement requires an array result")
    resolved = _resolve_wire(operand, environment)
    wires = resolved if is_array else [resolved]
    bits = []
    for wire in wires:
        bit = measure_free(builder, wire)
        bits.append(bit)
    # Views and SSA versions can share a physical wire under different keys.
    # Retire all measured aliases in one pass so block cleanup cannot free a
    # consumed root wire again, while untouched root qubits remain live.
    consumed = set(wires)
    for key, wire in list(live_qubits.items()):
        if wire in consumed:
            live_qubits.pop(key)
    environment[operation.results[0].uuid] = bits if is_array else bits[0]


def _lower_measure_qfixed(
    operation: MeasureQFixedOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
) -> None:
    """Measure and decode a fixed-point quantum register in the HUGR graph.

    Qamomile stores fixed-point registers least-significant bit first. The
    target therefore converts each destructive measurement result to Float,
    applies its positional weight, and sums the terms inside the program
    graph instead of introducing a host-side classical segment.

    Args:
        operation (MeasureQFixedOperation): Fixed-point measurement to lower.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping to update.
        live_qubits (dict[str, Any]): Live quantum mapping to update.

    Raises:
        EmitError: If the fixed-point carrier is not a nonempty qubit array or
            its declared bit width disagrees with the carrier width.
    """
    from hugr import tys
    from hugr.std.float import FLOAT_OPS_EXTENSION, FLOAT_T, FloatVal
    from hugr.std.int import CONVERSIONS_EXTENSION, int_t

    carrier = _resolve_wire(operation.operands[0], environment)
    if not isinstance(carrier, list) or not carrier:
        raise EmitError("HUGR fixed-point measurement requires a qubit array")
    num_bits = operation.num_bits or len(carrier)
    if num_bits != len(carrier):
        raise EmitError(
            "HUGR fixed-point measurement width disagrees with its qubit carrier"
        )

    bit_int_type = int_t(0)
    from_bool = CONVERSIONS_EXTENSION.get_op("ifrombool").instantiate()
    to_float = CONVERSIONS_EXTENSION.get_op("convert_u").instantiate(
        list(bit_int_type.args),
        concrete_signature=tys.FunctionType([bit_int_type], [FLOAT_T]),
    )
    binary_float_signature = tys.FunctionType(
        [FLOAT_T, FLOAT_T],
        [FLOAT_T],
    )
    multiply = FLOAT_OPS_EXTENSION.get_op("fmul").instantiate(
        concrete_signature=binary_float_signature
    )
    add = FLOAT_OPS_EXTENSION.get_op("fadd").instantiate(
        concrete_signature=binary_float_signature
    )
    [total] = builder.load(FloatVal(0.0))
    for index, wire in enumerate(carrier):
        bit = measure_free(builder, wire)
        for key, live_wire in list(live_qubits.items()):
            if live_wire == wire:
                live_qubits.pop(key)
        [integer] = builder.add_op(from_bool, bit)
        [term] = builder.add_op(to_float, integer)
        exponent = operation.int_bits - num_bits + index
        if exponent != 0:
            [factor] = builder.load(FloatVal(2.0**exponent))
            [term] = builder.add_op(multiply, term, factor)
        [total] = builder.add_op(add, total, term)
    environment[operation.results[0].uuid] = total


def _decode_qint_bits(bits: list[Any], builder: Any) -> Any:
    """Decode least-significant-first bits using exact 64-bit integer operations.

    Args:
        bits (list[Any]): Boolean wires in register order, at most 64 bits.
        builder (Any): HUGR dataflow builder.

    Returns:
        Any: Unsigned 64-bit integer wire, including zero for an empty input.

    Raises:
        EmitError: If the bit count exceeds the HUGR UInt carrier width.
    """
    from hugr import tys
    from hugr.std.int import CONVERSIONS_EXTENSION, INT_OPS_EXTENSION, int_t

    _qint_width(QUIntType(width=len(bits)))
    integer_type = _hugr_uint_type()
    bit_type = int_t(0)
    from_bool = CONVERSIONS_EXTENSION.get_op("ifrombool").instantiate()
    widen = INT_OPS_EXTENSION.get_op("iwiden_u").instantiate(
        [*bit_type.args, *integer_type.args],
        concrete_signature=tys.FunctionType([bit_type], [integer_type]),
    )
    signature = tys.FunctionType([integer_type, integer_type], [integer_type])
    multiply = INT_OPS_EXTENSION.get_op("imul").instantiate(
        list(integer_type.args), concrete_signature=signature
    )
    add = INT_OPS_EXTENSION.get_op("iadd").instantiate(
        list(integer_type.args), concrete_signature=signature
    )
    [total] = builder.load(_hugr_uint_value(0))
    for index, bit in enumerate(bits):
        [integer] = builder.add_op(from_bool, bit)
        [term] = builder.add_op(widen, integer)
        if index:
            [weight] = builder.load(_hugr_uint_value(1 << index))
            [term] = builder.add_op(multiply, term, weight)
        [total] = builder.add_op(add, total, term)
    return total


def _lower_measure_qint(
    operation: MeasureQIntOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
) -> None:
    """Destructively measure a QInt and decode it inside the HUGR graph.

    Args:
        operation (MeasureQIntOperation): Quantum integer measurement to lower.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping to update.
        live_qubits (dict[str, Any]): Live physical quantum aliases to retire.

    Raises:
        EmitError: If the operand or result type is invalid, the width is
            unresolved or outside zero to 64, or the carrier width disagrees.
    """
    if (
        len(operation.operands) != 1
        or not isinstance(operation.operands[0].type, QUIntType)
        or len(operation.results) != 1
        or not isinstance(operation.results[0].type, UIntType)
    ):
        raise EmitError(
            "HUGR QInt measurement requires one QInt operand and UInt result"
        )
    width = _qint_width(operation.operands[0].type)
    carrier = _resolve_wire(operation.operands[0], environment)
    if not isinstance(carrier, list) or len(carrier) != width:
        raise EmitError("HUGR QInt measurement width disagrees with its qubit carrier")
    bits = []
    for wire in carrier:
        bit = measure_free(builder, wire)
        bits.append(bit)
    consumed = set(carrier)
    for key, wire in list(live_qubits.items()):
        if wire in consumed:
            live_qubits.pop(key)
    environment[operation.results[0].uuid] = _decode_qint_bits(bits, builder)


def _lower_cast(
    operation: CastOperation,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
) -> None:
    """Alias a fixed-width quantum register to its original carrier.

    Args:
        operation (CastOperation): Quantum reinterpretation operation.
        environment (dict[str, Any]): Available scalar and array wires.
        live_qubits (dict[str, Any]): Live physical quantum aliases to update.

    Raises:
        EmitError: If cast arity or declared width disagrees with its carrier.
    """
    if len(operation.operands) != 1 or len(operation.results) != 1:
        raise EmitError("HUGR cast requires one source and one result")
    carrier = _resolve_wire(operation.operands[0], environment)
    width = len(carrier) if isinstance(carrier, list) else 1
    if operation.qubit_mapping and len(operation.qubit_mapping) != width:
        raise EmitError("HUGR cast width disagrees with its quantum carrier")
    result = operation.results[0]
    if isinstance(result.type, QUIntType):
        if not isinstance(carrier, list) or _qint_width(result.type) != width:
            raise EmitError("HUGR QInt cast width disagrees with its qubit carrier")
        _publish_transformed_result(
            operation.operands[0], result, carrier, environment, live_qubits
        )
        return
    environment[operation.results[0].uuid] = carrier


def _lower_project(
    operation: ProjectOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
) -> None:
    """Lower Pauli-basis projection while retaining the projected qubit.

    Args:
        operation (ProjectOperation): Projection operation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        live_qubits (dict[str, Any]): Live quantum mapping.
    """
    from tket_exts import quantum

    operand = operation.operands[0]
    qubit = _resolve_wire(operand, environment)
    if operation.axis == "x":
        [qubit] = builder.add_op(quantum.H, qubit)
    elif operation.axis == "y":
        [qubit] = builder.add_op(quantum.Sdg, qubit)
        [qubit] = builder.add_op(quantum.H, qubit)
    qubit, bit = builder.add_op(quantum.measure, qubit)
    if operation.axis == "x":
        [qubit] = builder.add_op(quantum.H, qubit)
    elif operation.axis == "y":
        [qubit] = builder.add_op(quantum.H, qubit)
        [qubit] = builder.add_op(quantum.S, qubit)
    _replace_quantum_results(
        [operand],
        [operation.results[0]],
        [qubit],
        environment,
        live_qubits,
    )
    environment[operation.results[1].uuid] = bit


def _lower_reset(
    operation: ResetOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
) -> None:
    """Lower qubit reset through TKET's quantum extension.

    Args:
        operation (ResetOperation): Qubit reset operation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        live_qubits (dict[str, Any]): Live quantum mapping.
    """
    from tket_exts import quantum

    operand = operation.operands[0]
    [wire] = builder.add_op(quantum.reset, _resolve_wire(operand, environment))
    _replace_quantum_results(
        [operand], operation.results, [wire], environment, live_qubits
    )


def _lower_call(
    operation: InvokeOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    functions: dict[CallableRef, Any],
) -> None:
    """Preserve a direct callable invocation as a HUGR function call.

    Args:
        operation (InvokeOperation): Semantic callable invocation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        live_qubits (dict[str, Any]): Live quantum mapping.
        functions (dict[CallableRef, Any]): Predeclared HUGR functions.

    Raises:
        EmitError: If the call is transformed, opaque, unresolved, or has an
            unsupported carrier width.
    """
    if operation.transform is not CallTransform.DIRECT:
        _lower_transformed_call(
            operation,
            builder,
            environment,
            live_qubits,
            functions,
        )
        return
    if operation.target not in functions:
        raise EmitError(f"Opaque HUGR callable {operation.target.name!r}")
    operands = [
        (
            _pack_value(value, environment, builder)
            if isinstance(value, (ArrayValue, TupleValue, DictValue))
            or isinstance(value.type, QUIntType)
            else _resolve_wire(value, environment)
            if value.type.is_quantum()
            else _resolve_classical_argument(value, builder, environment)
        )
        for value in operation.operands
    ]
    outputs = list(builder.call(functions[operation.target].parent_node, *operands))
    if len(outputs) != len(operation.results):
        raise EmitError("HUGR callable result arity mismatch")
    consumed_wires: list[Any] = []
    for operand in operation.operands:
        if not operand.type.is_quantum():
            continue
        resolved = _resolve_wire(operand, environment)
        consumed_wires.extend(resolved if isinstance(resolved, list) else [resolved])
    for key, live_wire in list(live_qubits.items()):
        if any(live_wire == consumed for consumed in consumed_wires):
            live_qubits.pop(key)
    quantum_sources = [value for value in operation.operands if value.type.is_quantum()]
    for result, wire in zip(operation.results, outputs, strict=True):
        if isinstance(result, (TupleValue, DictValue)):
            _unpack_input(result, wire, builder, environment)
        elif isinstance(result, ArrayValue) or isinstance(result.type, QUIntType):
            from hugr import ops

            element_types = _carrier_element_types(result)
            elements = list(builder.add_op(ops.UnpackTuple(element_types), wire))
            if result.type.is_quantum():
                source = next(
                    (
                        value
                        for value in quantum_sources
                        if value.logical_id == result.logical_id
                    ),
                    None,
                )
                _publish_transformed_result(
                    source,
                    result,
                    elements,
                    environment,
                    live_qubits,
                )
            else:
                environment[result.uuid] = elements
        elif result.type.is_quantum():
            source = next(
                (
                    value
                    for value in quantum_sources
                    if value.logical_id == result.logical_id
                ),
                None,
            )
            _publish_transformed_result(
                source,
                result,
                wire,
                environment,
                live_qubits,
            )
        else:
            environment[result.uuid] = wire


def _lower_select(
    operation: SelectOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    control_wires: list[Any] | None = None,
    inverse: bool = False,
) -> list[Any]:
    """Lower SELECT cases through the common coherent-call legalization path.

    Preserve the semantic operation until this target boundary. Each case
    applies only on its LSB-first index pattern, so unused index values retain
    identity and case-global phases remain observable on coherent indices.

    Args:
        operation (SelectOperation): Multiplexer with prepared case bodies.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        live_qubits (dict[str, Any]): Live quantum resource mapping.
        control_wires (list[Any] | None): Inherited coherent controls, active
            when all are one. Defaults to no inherited controls.
        inverse (bool): Whether to apply every case's adjoint. Defaults to false.

    Returns:
        list[Any]: Updated inherited control wires.

    Raises:
        EmitError: If the index width, quantum operand layout, or a case body
            cannot be lowered by the target.
    """
    operands = [*operation.index_operands, *operation.target_operands]
    if len(operands) != len(operation.results) or not operation.target_operands:
        raise EmitError(
            "SELECT quantum operand/result arity mismatch", operation="SelectOperation"
        )
    sources = list(operation.results) if inverse else operands
    destinations = operands if inverse else list(operation.results)
    index_sources = sources[: operation.num_index_args]
    targets = sources[operation.num_index_args :]
    inherited = list(control_wires or ())
    indices: list[Any] = []
    for source in index_sources:
        resolved = _resolve_wire(source, environment)
        indices.extend(resolved if isinstance(resolved, list) else [resolved])
    width = operation.num_index_qubits
    if isinstance(width, Value):
        width = (
            width.get_const()
            if width.is_constant()
            else environment.get(f"__index__:{width.uuid}")
        )
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise EmitError(
            "SELECT index width must resolve to a positive integer",
            operation="SelectOperation",
        )
    if width != len(indices) or (operation.num_cases - 1).bit_length() > width:
        raise EmitError(
            f"SELECT index arguments expanded to {len(indices)} qubit(s), but num_index_qubits resolves to {width}",
            operation="SelectOperation",
        )

    local = {
        key: list(value) if isinstance(value, list) else value
        for key, value in environment.items()
    }
    controls = [Value(type=QubitType(), name="") for _ in [*inherited, *indices]]
    for value, wire in zip(controls, [*inherited, *indices], strict=True):
        local[value.uuid] = wire
    for source in targets:
        resolved = _resolve_wire(source, environment)
        local[source.uuid] = list(resolved) if isinstance(resolved, list) else resolved

    for case_index, body in enumerate(operation.case_blocks):
        quantum_inputs = [
            value for value in body.input_values if value.type.is_quantum()
        ]
        broadcast = (
            len(targets) == len(quantum_inputs) == 1
            and isinstance(targets[0], ArrayValue)
            and not isinstance(quantum_inputs[0], ArrayValue)
        )
        target_sets = [targets]
        if broadcast:
            target_sets = []
            for wire in local[targets[0].uuid]:
                scalar = Value(type=QubitType(), name="")
                local[scalar.uuid] = wire
                target_sets.append([scalar])
        for case_targets in target_sets:
            case_operands = [*controls, *case_targets, *operation.param_operands]
            case_results = [*controls, *case_targets]
            activation = (case_index << len(inherited)) | ((1 << len(inherited)) - 1)
            call = ConcreteControlledU(
                block=body,
                num_controls=len(controls),
                operands=case_operands,
                results=case_results,
                control_value=activation,
            )
            _lower_transformed_call(call, builder, local, {}, {}, adjoint=inverse)
        if broadcast:
            local[targets[0].uuid] = [local[group[0].uuid] for group in target_sets]

    updated_controls = [local[value.uuid] for value in controls]
    offset = len(inherited)
    for source, destination in zip(
        index_sources, destinations[: operation.num_index_args], strict=True
    ):
        width = (
            len(_resolve_wire(source, environment))
            if isinstance(source, ArrayValue)
            else 1
        )
        selected = updated_controls[offset : offset + width]
        offset += width
        _publish_transformed_result(
            source,
            destination,
            selected if isinstance(source, ArrayValue) else selected[0],
            environment,
            live_qubits,
        )
    for source, destination in zip(
        targets, destinations[operation.num_index_args :], strict=True
    ):
        _publish_transformed_result(
            source, destination, local[source.uuid], environment, live_qubits
        )
    return updated_controls[: len(inherited)]


def _lower_transformed_call(
    operation: InvokeOperation | ControlledUOperation | InverseBlockOperation,
    builder: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
    functions: dict[CallableRef, Any],
    *,
    outer_controls: list[Any] | None = None,
    adjoint: bool = False,
) -> list[Any]:
    """Inline a transformed callable at the target legalization boundary.

    Args:
        operation (InvokeOperation | ControlledUOperation |
            InverseBlockOperation): Transformed invocation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.
        live_qubits (dict[str, Any]): Live quantum mapping.
        functions (dict[CallableRef, Any]): Predeclared HUGR functions.
        outer_controls (list[Any] | None): Inherited coherent controls from an
            enclosing transformed operation. Defaults to no outer controls.
        adjoint (bool): Whether to invert this invocation as part of an outer
            adjoint operation sequence. Defaults to false.

    Returns:
        list[Any]: Updated inherited coherent control wires.

    Raises:
        EmitError: If the callable body or transform profile is unsupported.
    """
    if isinstance(operation, InverseBlockOperation):
        body = operation.source_block
        controls = operation.control_qubits
        targets = operation.target_qubits
        classical = operation.parameters
        inverse = True
        display_name = operation.name
    elif isinstance(operation, ControlledUOperation):
        body = operation.block
        controls = operation.control_operands
        targets = [
            value for value in operation.target_operands if value.type.is_quantum()
        ]
        classical = operation.param_operands
        inverse = False
        display_name = "controlled"
    else:
        body = operation.body
        controls = operation.control_qubits
        targets = (
            operation.target_qubits
            if controls
            else [value for value in operation.operands if value.type.is_quantum()]
        )
        classical = [
            value
            for value in operation.operands
            if value.type.is_classical() or value.type.is_object()
        ]
        inverse = operation.transform.is_inverse
        display_name = operation.target.name
    result_quantum = [value for value in operation.results if value.type.is_quantum()]
    if adjoint:
        result_quantum, sources = [*controls, *targets], result_quantum
        controls, targets = sources[: len(controls)], sources[len(controls) :]
        inverse = not inverse
    if body is None:
        raise EmitError(f"Transformed HUGR callable {display_name!r} is opaque")
    body = inline_callables(body)
    static_bindings = {}
    for formal, actual in pair_block_operands(body, [*targets, *classical]):
        if isinstance(actual, Value) and not actual.type.is_quantum():
            concrete = (
                actual.get_const()
                if actual.is_constant()
                else environment.get(f"__index__:{actual.uuid}")
            )
            if concrete is not None:
                static_bindings[formal.uuid] = concrete
    if any(isinstance(nested, IfOperation) for nested in body.operations):
        body = lower_compile_time_ifs_preserving_loop_conditions(body, static_bindings)
    power = _resolve_transformed_power(operation, environment)
    # Array carriers are mutable lists. Keep body-local element updates from
    # changing parent aliases before result publication consumes the old wires.
    local = {
        key: list(value) if isinstance(value, list) else value
        for key, value in environment.items()
    }
    body_quantum_inputs = [
        value for value in body.input_values if value.type.is_quantum()
    ]
    body_classical_inputs = [
        value
        for value in body.input_values
        if value.type.is_classical() or value.type.is_object()
    ]
    body_quantum_outputs = [
        value for value in body.output_values if value.type.is_quantum()
    ]
    quantum_entry = body_quantum_outputs if inverse else body_quantum_inputs
    if inverse:
        if len(quantum_entry) != len(targets):
            raise EmitError("HUGR transformed call quantum arity mismatch")
        for formal, actual in zip(quantum_entry, targets, strict=True):
            resolved = _resolve_wire(actual, environment)
            local[formal.uuid] = (
                list(resolved) if isinstance(resolved, list) else resolved
            )
        if len(body_classical_inputs) != len(classical):
            raise EmitError("HUGR transformed call classical arity mismatch")
        pairs = zip(body_classical_inputs, classical, strict=True)
    else:
        operand_pairs = pair_block_operands(body, [*targets, *classical])
        if len(operand_pairs) != len(body.input_values):
            raise EmitError("HUGR transformed call operand arity mismatch")
        pairs = (
            (formal, actual)
            for formal, actual in operand_pairs
            if not formal.type.is_quantum()
        )
        for formal, actual in operand_pairs:
            if formal.type.is_quantum():
                resolved = _resolve_wire(cast(Value, actual), environment)
                local[formal.uuid] = (
                    list(resolved) if isinstance(resolved, list) else resolved
                )
    for formal, actual in pairs:
        actual_value = cast(Value, actual)
        resolved = _resolve_classical_argument(
            actual_value,
            builder,
            environment,
        )
        local[formal.uuid] = resolved
        known_index: Any = (
            actual_value.get_const()
            if actual_value.is_constant()
            else environment.get(f"__index__:{actual_value.uuid}")
        )
        if (
            isinstance(formal.type, UIntType)
            and not isinstance(known_index, bool)
            and isinstance(known_index, int)
        ):
            local[f"__index__:{formal.uuid}"] = known_index
        parameter_name = formal.parameter_name()
        if parameter_name is not None:
            local[f"__parameter__:{parameter_name}"] = resolved

    control_wires = []
    for value in controls:
        resolved = _resolve_wire(value, environment)
        control_wires.extend(resolved if isinstance(resolved, list) else [resolved])
    control_value = _transformed_control_value(operation)
    if power > 0 and control_value is not None:
        control_wires = _toggle_zero_controls(
            builder,
            control_wires,
            control_value,
        )
    inherited = list(outer_controls or ())
    control_wires = [*inherited, *control_wires]
    for _ in range(power):
        control_wires = _lower_transformed_operations(
            body.operations,
            builder,
            local,
            control_wires,
            inverse,
        )
    inherited, control_wires = (
        control_wires[: len(inherited)],
        control_wires[len(inherited) :],
    )
    if power > 0 and control_value is not None:
        control_wires = _toggle_zero_controls(
            builder,
            control_wires,
            control_value,
            reverse=True,
        )

    quantum_exit = body_quantum_inputs if inverse else body_quantum_outputs
    result_controls = result_quantum[: len(controls)]
    result_targets = result_quantum[len(controls) :]
    for actual in [*controls, *targets]:
        live_qubits.pop(_quantum_key(actual, environment), None)
    control_offset = 0
    for source, result in zip(controls, result_controls, strict=True):
        width = _array_size(source) if isinstance(source, ArrayValue) else 1
        selected = control_wires[control_offset : control_offset + width]
        control_offset += width
        wire: Any = selected if isinstance(result, ArrayValue) else selected[0]
        _publish_transformed_result(source, result, wire, environment, live_qubits)
    if power == 0:
        for source, result in zip(targets, result_targets, strict=True):
            wire = _resolve_wire(source, environment)
            _publish_transformed_result(
                source,
                result,
                wire,
                environment,
                live_qubits,
            )
        return inherited
    for source, result, formal in zip(
        targets, result_targets, quantum_exit, strict=True
    ):
        wire = local.get(formal.uuid)
        if wire is None:
            entry = next(
                (
                    value
                    for value in quantum_entry
                    if value.logical_id == formal.logical_id
                ),
                None,
            )
            if entry is None or entry.uuid not in local:
                raise EmitError(
                    "HUGR transformed call cannot resolve a zero-trip quantum exit"
                )
            wire = local[entry.uuid]
            local[formal.uuid] = wire
        _publish_transformed_result(source, result, wire, environment, live_qubits)
    return inherited


def _transformed_control_value(
    operation: InvokeOperation | ControlledUOperation | InverseBlockOperation,
) -> int | None:
    """Return the activation value carried by a transformed call.

    Args:
        operation (InvokeOperation | ControlledUOperation |
            InverseBlockOperation): Transformed operation being lowered.

    Returns:
        int | None: LSB-first activation value, or ``None`` for all-ones.
    """
    if isinstance(operation, (ConcreteControlledU, InverseBlockOperation)):
        return operation.control_value
    if isinstance(operation, InvokeOperation) and operation.transform.is_controlled:
        return operation.control_value
    return None


def _toggle_zero_controls(
    builder: Any,
    control_wires: list[Any],
    control_value: int,
    *,
    reverse: bool = False,
) -> list[Any]:
    """Apply X to control wires whose required activation bit is zero.

    HUGR quantum wires are linear, so each X result replaces the consumed
    wire. The returned list must be used both for the transformed body and for
    the closing bracket.

    Args:
        builder (Any): HUGR dataflow builder.
        control_wires (list[Any]): Current control wires in LSB-first order.
        control_value (int): Required computational-basis value.
        reverse (bool): Whether to visit bracket positions in reverse order.
            Defaults to ``False``.

    Returns:
        list[Any]: Updated linear control wires after the X gates.

    Raises:
        EmitError: If no physical controls are available for the value.
        TypeError: If ``control_value`` is not a Python ``int``.
        ValueError: If the activation value does not fit the control width.
    """
    if not control_wires:
        raise EmitError(
            "HUGR transformed control_value requires physical control wires."
        )
    from tket_exts import quantum

    pattern = control_pattern_for_value(control_value, len(control_wires))
    positions = [index for index, required in enumerate(pattern) if required == 0]
    if reverse:
        positions.reverse()
    updated = list(control_wires)
    for position in positions:
        [updated[position]] = builder.add_op(quantum.X, updated[position])
    return updated


def _lower_transformed_operations(
    operations: list[Operation],
    builder: Any,
    environment: dict[str, Any],
    control_wires: list[Any],
    inverse: bool,
) -> list[Any]:
    """Lower one transformable operation sequence, including static loops.

    Classical scalar setup is evaluated in source order even for an inverse
    call. Quantum operations are then emitted in reverse order with their
    adjoints, which preserves parameter dependencies without pretending that
    classical value construction itself is unitary.

    Args:
        operations (list[Operation]): Source-order body operations.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): Body-local UUID-to-wire mapping.
        control_wires (list[Any]): Current linear control wires, or an empty
            list for an uncontrolled inverse.
        inverse (bool): Whether to emit the adjoint operation sequence.

    Returns:
        list[Any]: Updated linear control wires.

    Raises:
        EmitError: If an operation is not reversible in the supported HUGR
            transformed-call profile.
    """
    merged_outputs: list[ValueLike] = [
        result
        for operation in operations
        if isinstance(operation, IfOperation)
        for result in operation.results
        if result.type.is_quantum()
    ]
    specialized_outputs = merged_outputs
    if merged_outputs:
        bindings = {
            key.removeprefix("__index__:"): value
            for key, value in environment.items()
            if key.startswith("__index__:")
        }
        specialized = lower_compile_time_ifs_preserving_loop_conditions(
            Block(operations=operations, output_values=merged_outputs), bindings
        )
        operations = specialized.operations
        specialized_outputs = specialized.output_values
        if inverse:
            for original, selected in zip(
                merged_outputs, specialized_outputs, strict=True
            ):
                if original.uuid in environment:
                    environment[selected.uuid] = environment[original.uuid]
    if inverse:
        for operation in operations:
            if isinstance(operation, CInitOperation):
                _lower_cinit(operation, builder, environment)
            elif isinstance(operation, BinOp):
                _lower_binop(operation, builder, environment)

    sequence = reversed(operations) if inverse else operations
    for operation in sequence:
        if isinstance(operation, ReturnOperation):
            continue
        if isinstance(operation, CInitOperation):
            if not inverse:
                _lower_cinit(operation, builder, environment)
            continue
        if isinstance(operation, BinOp):
            if not inverse:
                _lower_binop(operation, builder, environment)
            continue
        if isinstance(operation, ForOperation):
            control_wires = _lower_transformed_static_for(
                operation,
                builder,
                environment,
                control_wires,
                inverse,
            )
            continue
        if isinstance(
            operation, (InvokeOperation, ControlledUOperation, InverseBlockOperation)
        ):
            control_wires = _lower_transformed_call(
                operation,
                builder,
                environment,
                {},
                {},
                outer_controls=control_wires,
                adjoint=inverse,
            )
            continue
        if isinstance(operation, SelectOperation):
            control_wires = _lower_select(
                operation, builder, environment, {}, control_wires, inverse
            )
            continue
        if isinstance(operation, GlobalPhaseOperation):
            direction = -1.0 if inverse else 1.0
            if control_wires:
                control_wires = _lower_phase_on_controls(
                    operation.phase,
                    builder,
                    environment,
                    control_wires,
                    direction,
                )
            else:
                _lower_global_phase(
                    operation.phase,
                    builder,
                    environment,
                    scale=direction,
                )
            continue
        if isinstance(operation, PauliEvolveOp):
            if not control_wires:
                _lower_pauli_evolution(
                    operation,
                    builder,
                    environment,
                    {},
                    inverse=inverse,
                )
                continue
            if len(control_wires) != 1:
                raise EmitError(
                    "HUGR transformed Pauli evolution supports exactly one control"
                )
            control_wires[0] = _lower_controlled_pauli_evolution(
                operation,
                builder,
                environment,
                control_wires[0],
                inverse,
            )
            continue
        if not isinstance(operation, GateOperation):
            raise EmitError(
                "HUGR transformed calls currently support primitive unitary "
                "operations and statically bounded for-loops; found "
                f"{type(operation).__name__}",
                operation=type(operation).__name__,
            )
        if control_wires:
            control_wires = _lower_controlled_gate(
                operation,
                builder,
                environment,
                control_wires,
                inverse,
            )
        else:
            lowered_gate = operation
            if inverse:
                lowered_gate = dataclasses.replace(
                    operation,
                    operands=[
                        *operation.results,
                        *([operation.theta] if operation.theta is not None else []),
                    ],
                    results=list(operation.qubit_operands),
                )
            _lower_gate(lowered_gate, builder, environment, {}, inverse=inverse)
    if not inverse:
        for original, selected in zip(merged_outputs, specialized_outputs, strict=True):
            environment[original.uuid] = _resolve_wire(
                cast(Value, selected), environment
            )
    return control_wires


def _lower_transformed_static_for(
    operation: ForOperation,
    builder: Any,
    environment: dict[str, Any],
    control_wires: list[Any],
    inverse: bool,
) -> list[Any]:
    """Unroll a static for-loop inside a controlled or inverse callable.

    Inverse lowering traverses both the iteration range and each iteration's
    quantum operation sequence backwards. Runtime bounds stay outside this
    profile because HUGR does not yet thread quantum controls through a native
    loop region, while loop-carried values would also require reversible region
    state or iteration history for inversion.

    Args:
        operation (ForOperation): Loop operation to unroll.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): Body-local UUID-to-wire mapping.
        control_wires (list[Any]): Current linear control wires, or an empty
            list for an uncontrolled inverse.
        inverse (bool): Whether to emit the adjoint loop.

    Returns:
        list[Any]: Updated linear control wires.

    Raises:
        EmitError: If loop metadata is malformed, a bound is dynamic, the
            step is zero, or the loop carries values between iterations.
    """
    try:
        validate_region_args(operation)
    except ValueError as error:
        raise EmitError(str(error), operation="ForOperation") from error
    if operation.region_args or operation.loop_carried_rebinds:
        names = [region.var_name for region in operation.region_args]
        names.extend(rebind.var_name for rebind in operation.loop_carried_rebinds)
        detail = f" ({', '.join(names)})" if names else ""
        raise EmitError(
            f"HUGR transformed for-loops do not support loop-carried values{detail}.",
            operation="ForOperation",
        )
    if len(operation.operands) < 3:
        raise EmitError(
            "HUGR transformed for-loop requires start, stop, and step operands",
            operation="ForOperation",
        )
    bounds: list[int] = []
    for value in operation.operands[:3]:
        resolved: Any = (
            value.get_const()
            if value.is_constant()
            else environment.get(f"__index__:{value.uuid}")
        )
        if isinstance(resolved, bool) or not isinstance(resolved, int):
            raise EmitError(
                "HUGR transformed for-loop bounds must be compile-time constants",
                operation="ForOperation",
            )
        bounds.append(resolved)
    start, stop, step = bounds
    if step == 0:
        raise EmitError(
            "HUGR transformed for-loop step cannot be zero",
            operation="ForOperation",
        )
    indices = range(start, stop, step)
    if not indices:
        _alias_zero_trip_transformed_quantum_values(
            operation.operations,
            environment,
            inverse,
        )
        return control_wires
    sequence = reversed(indices) if inverse else indices
    for index in sequence:
        if operation.loop_var_value is not None:
            [loop_wire] = builder.load(_hugr_uint_value(index))
            environment[operation.loop_var_value.uuid] = loop_wire
            environment[f"__index__:{operation.loop_var_value.uuid}"] = index
        control_wires = _lower_transformed_operations(
            operation.operations,
            builder,
            environment,
            control_wires,
            inverse,
        )
    return control_wires


def _alias_zero_trip_transformed_quantum_values(
    operations: list[Operation],
    environment: dict[str, Any],
    inverse: bool,
) -> None:
    """Alias phantom loop-body SSA values to the unchanged boundary wire.

    A loop body is traced once even when its specialized range is empty, so
    later operations can refer to SSA values that the unrolled body never
    produces. Values sharing a logical quantum identity represent the same
    unchanged resource in that case. Candidate order follows the lowering
    direction so forward calls prefer body inputs and inverse calls prefer
    body outputs.

    Args:
        operations (list[Operation]): Operations in the zero-trip loop body.
        environment (dict[str, Any]): Body-local UUID-to-wire mapping to
            extend with zero-trip aliases.
        inverse (bool): Whether the surrounding transformed call is lowered
            in reverse.
    """
    values_by_logical_id: dict[str, list[Value]] = {}

    def record(values: Iterable[ValueBase]) -> None:
        """Collect quantum SSA values in directional preference order.

        Args:
            values (Iterable[ValueBase]): Values exposed by one operation
                boundary.
        """
        for value in values:
            if not isinstance(value, Value) or not value.type.is_quantum():
                continue
            candidates = values_by_logical_id.setdefault(value.logical_id, [])
            if all(candidate.uuid != value.uuid for candidate in candidates):
                candidates.append(value)

    def visit(nested_operations: list[Operation]) -> None:
        """Collect values recursively from one nested operation sequence.

        Args:
            nested_operations (list[Operation]): Operation sequence to visit.
        """
        sequence = reversed(nested_operations) if inverse else nested_operations
        for nested_operation in sequence:
            leading = (
                list(nested_operation.results)
                if inverse
                else nested_operation.all_input_values()
            )
            trailing = (
                nested_operation.all_input_values()
                if inverse
                else list(nested_operation.results)
            )
            record(leading)
            if isinstance(nested_operation, HasNestedOps):
                nested_lists = nested_operation.nested_op_lists()
                if inverse:
                    nested_lists = list(reversed(nested_lists))
                for nested_list in nested_lists:
                    visit(nested_list)
            record(trailing)

    visit(operations)
    for candidates in values_by_logical_id.values():
        wire = None
        for candidate in candidates:
            try:
                wire = _resolve_wire(candidate, environment)
            except EmitError:
                continue
            break
        if wire is None:
            continue
        for candidate in candidates:
            environment[candidate.uuid] = wire


def _resolve_transformed_power(
    operation: InvokeOperation | ControlledUOperation | InverseBlockOperation,
    environment: dict[str, Any],
) -> int:
    """Resolve a transformed call's statically known nonnegative power.

    Args:
        operation (InvokeOperation | ControlledUOperation |
            InverseBlockOperation): Transformed call being lowered.
        environment (dict[str, Any]): UUID-to-wire and compile-time value
            mapping.

    Returns:
        int: Nonnegative number of complete body applications.

    Raises:
        EmitError: If a controlled-call power is dynamic or invalid.
    """
    if not isinstance(operation, ControlledUOperation):
        return 1
    power = operation.power
    if not isinstance(power, Value):
        resolved: Any = power
    elif power.is_constant():
        resolved = power.get_const()
    else:
        resolved = environment.get(f"__index__:{power.uuid}")
    if resolved is None:
        raise EmitError(
            "HUGR transformed call power must be a compile-time nonnegative integer",
            operation="ControlledUOperation",
        )
    try:
        return coerce_nonnegative_integral(
            resolved,
            label="HUGR transformed call power",
        )
    except (TypeError, ValueError) as error:
        raise EmitError(
            str(error),
            operation="ControlledUOperation",
        ) from error


def _publish_transformed_result(
    source: Value | None,
    result: Value,
    wire: Any,
    environment: dict[str, Any],
    live_qubits: dict[str, Any],
) -> None:
    """Publish quantum call or cast results and their containing array versions.

    Args:
        source (Value | None): Same-resource quantum value consumed by the
            call, or ``None`` when the result has no input lineage.
        result (Value): Quantum SSA value produced by the transformed call.
        wire (Any): Resulting linear HUGR wire, or a list for arrays and QInts.
        environment (dict[str, Any]): UUID-to-wire mapping to update.
        live_qubits (dict[str, Any]): Live quantum resource mapping to update.

    Raises:
        EmitError: If a result array version cannot be reconstructed.
    """
    if isinstance(result, ArrayValue) or isinstance(result.type, QUIntType):
        if not isinstance(wire, list):
            raise EmitError(
                f"HUGR array result {result.name!r} did not produce linear elements"
            )
        source_wires: list[Any] = (
            _resolve_wire(source, environment)
            if source is not None
            and (isinstance(source, ArrayValue) or isinstance(source.type, QUIntType))
            else []
        )
        if source is not None:
            _replace_environment_aliases(environment, source_wires, wire)
            environment[source.uuid] = wire
        environment[result.uuid] = wire
        for key, live_wire in list(live_qubits.items()):
            if any(live_wire == source_wire for source_wire in source_wires):
                live_qubits.pop(key)
        for index, element in enumerate(wire):
            live_qubits[f"{result.uuid}:{index}"] = element
        return

    previous = _resolve_wire(source, environment) if source is not None else None
    for key, live_wire in list(live_qubits.items()):
        if live_wire == previous:
            live_qubits.pop(key)
    if source is not None:
        _replace_environment_aliases(environment, previous, wire)
        environment[source.uuid] = wire
        source_address = _array_address(source, environment)
        if source_address is not None:
            source_root, source_index = source_address
            environment[source_root][source_index] = wire
        live_qubits.pop(_quantum_key(source, environment), None)
    environment[result.uuid] = wire
    address = _array_address(result, environment)
    if address is not None:
        root_uuid, index = address
        if root_uuid not in environment:
            source_address = (
                _array_address(source, environment) if source is not None else None
            )
            if source_address is None or source_address[0] not in environment:
                raise EmitError(f"Cannot reconstruct HUGR array result {result.name!r}")
            environment[root_uuid] = list(environment[source_address[0]])
        environment[root_uuid][index] = wire
    live_qubits[_quantum_key(result, environment)] = wire
    if (
        source is not None
        and source.parent_array is not None
        and source.uuid != result.uuid
    ):
        environment.pop(source.uuid, None)


def _lower_controlled_pauli_evolution(
    operation: PauliEvolveOp,
    builder: Any,
    environment: dict[str, Any],
    control: Any,
    inverse: bool,
) -> Any:
    """Lower a one-control Pauli evolution through TKET controlled rotations.

    Basis changes and parity ladders are emitted unconditionally around each
    controlled rotation; they cancel when the control is zero and therefore
    preserve the whole-call semantics without distributing control onto every
    primitive gate.

    Args:
        operation (PauliEvolveOp): Pauli evolution inside a transformed body.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): Body-local UUID-to-wire mapping.
        control (Any): Current linear control-qubit wire.
        inverse (bool): Whether to apply the inverse evolution.

    Returns:
        Any: Updated linear control-qubit wire.

    Raises:
        EmitError: If the Hamiltonian or fixed target vector cannot be
            resolved, or a term addresses outside that vector.
    """
    from tket_exts import quantum

    import qamomile.observable as qm_o

    qubit_operand = operation.qubits
    result = operation.evolved_qubits
    source = result if inverse else qubit_operand
    destination = qubit_operand if inverse else result
    if not isinstance(source, ArrayValue) or not isinstance(destination, ArrayValue):
        raise EmitError("Controlled HUGR Pauli evolution requires a fixed vector")
    if source.uuid not in environment:
        raise EmitError("Controlled HUGR Pauli evolution cannot resolve its vector")
    if operation.observable.is_constant():
        hamiltonian = cast(Any, operation.observable.get_const())
    else:
        hamiltonian = environment.get(operation.observable.uuid)
        parameter_name = operation.observable.parameter_name()
        if hamiltonian is None and parameter_name is not None:
            hamiltonian = environment.get(f"__parameter__:{parameter_name}")
    if not isinstance(hamiltonian, qm_o.Hamiltonian):
        raise EmitError("Controlled HUGR Pauli evolution requires a bound Hamiltonian")
    _validate_pauli_evolution_hamiltonian(hamiltonian)

    qubits = list(environment[source.uuid])
    direction = -1.0 if inverse else 1.0
    constant_value = float(hamiltonian.constant.real)
    if constant_value:
        _lower_global_phase(
            operation.gamma,
            builder,
            environment,
            scale=-0.5 * direction * constant_value,
        )
        rotation = _rotation_wire(
            builder,
            operation.gamma,
            environment,
            scale=-direction * constant_value,
        )
        [control] = builder.add_op(quantum.Rz, control, rotation)
    for operators, coefficient in hamiltonian:
        coefficient_value = float(coefficient.real)
        if is_close_zero(abs(coefficient_value)):
            continue
        selected_indices = [item.index for item in operators]
        if any(index < 0 or index >= len(qubits) for index in selected_indices):
            raise EmitError("Controlled HUGR Pauli term exceeds the target vector")
        selected = [qubits[index] for index in selected_indices]
        for item_index, (item, wire) in enumerate(
            zip(operators, selected, strict=True)
        ):
            if item.pauli is qm_o.Pauli.X:
                [wire] = builder.add_op(quantum.H, wire)
            elif item.pauli is qm_o.Pauli.Y:
                [wire] = builder.add_op(quantum.Sdg, wire)
                [wire] = builder.add_op(quantum.H, wire)
            selected[item_index] = wire
        for index in range(len(selected) - 1):
            selected[index], selected[index + 1] = builder.add_op(
                quantum.CX,
                selected[index],
                selected[index + 1],
            )
        rotation = _rotation_wire(
            builder,
            operation.gamma,
            environment,
            scale=direction * 2.0 * coefficient_value,
        )
        control, selected[-1] = builder.add_op(
            quantum.CRz,
            control,
            selected[-1],
            rotation,
        )
        for index in range(len(selected) - 2, -1, -1):
            selected[index], selected[index + 1] = builder.add_op(
                quantum.CX,
                selected[index],
                selected[index + 1],
            )
        for item_index in range(len(operators) - 1, -1, -1):
            item = operators[item_index]
            wire = selected[item_index]
            if item.pauli is qm_o.Pauli.X:
                [wire] = builder.add_op(quantum.H, wire)
            elif item.pauli is qm_o.Pauli.Y:
                [wire] = builder.add_op(quantum.H, wire)
                [wire] = builder.add_op(quantum.S, wire)
            qubits[item.index] = wire

    environment[source.uuid] = qubits
    environment[destination.uuid] = qubits
    return control


def _validate_pauli_evolution_hamiltonian(hamiltonian: Any) -> None:
    """Reject non-Hermitian coefficients before HUGR gate synthesis.

    Args:
        hamiltonian (Any): Bound Qamomile Hamiltonian.

    Raises:
        EmitError: If the identity or a Pauli coefficient is non-finite or has
            a material imaginary component.
    """
    from qamomile.observable.hamiltonian import HERMITIAN_IMAG_ATOL

    constant = complex(hamiltonian.constant)
    if not math.isfinite(constant.real) or not math.isfinite(constant.imag):
        raise EmitError("HUGR Pauli evolution requires finite Hamiltonian coefficients")
    if abs(constant.imag) > HERMITIAN_IMAG_ATOL:
        raise EmitError(
            "HUGR Pauli evolution requires a Hermitian Hamiltonian; "
            "the identity coefficient is non-real"
        )
    for operators, coefficient in hamiltonian:
        numeric_coefficient = complex(coefficient)
        if not math.isfinite(numeric_coefficient.real) or not math.isfinite(
            numeric_coefficient.imag
        ):
            raise EmitError(
                "HUGR Pauli evolution requires finite Hamiltonian coefficients; "
                f"found {coefficient} on term {operators}"
            )
        if abs(numeric_coefficient.imag) > HERMITIAN_IMAG_ATOL:
            raise EmitError(
                "HUGR Pauli evolution requires a Hermitian Hamiltonian; "
                f"coefficient {coefficient} on term {operators} is non-real"
            )


def _lower_controlled_gate(
    operation: GateOperation,
    builder: Any,
    environment: dict[str, Any],
    controls: list[Any],
    inverse: bool,
) -> list[Any]:
    """Lower a primitive or broadcast gate under coherent controls.

    Args:
        operation (GateOperation): Primitive body gate.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): Body-local wire mapping.
        controls (list[Any]): Current coherent control wires.
        inverse (bool): Whether to emit the adjoint gate.

    Returns:
        list[Any]: Updated linear control wires.

    Raises:
        EmitError: If the primitive or vector layout is unsupported.
    """
    sources = operation.results if inverse else operation.qubit_operands
    destinations = operation.qubit_operands if inverse else operation.results
    targets = [_resolve_wire(source, environment) for source in sources]
    if any(isinstance(wire, list) for wire in targets):
        if len(targets) != 1 or not isinstance(targets[0], list):
            raise EmitError("HUGR supports only unary broadcast controlled array gates")
        outputs = []
        for wire in targets[0]:
            controls, updated = _lower_controlled_primitive(
                operation, builder, environment, controls, [wire], inverse
            )
            outputs.extend(updated)
        result_wires = [outputs]
    else:
        controls, result_wires = _lower_controlled_primitive(
            operation, builder, environment, controls, targets, inverse
        )
    for source, destination, previous, wire in zip(
        sources, destinations, targets, result_wires, strict=True
    ):
        if isinstance(destination, ArrayValue):
            _publish_transformed_result(source, destination, wire, environment, {})
            continue
        _replace_environment_aliases(environment, previous, wire)
        environment[destination.uuid] = wire
        address = _array_address(destination, environment)
        if address is not None:
            root_uuid, index = address
            environment[root_uuid][index] = wire
            if source.uuid != destination.uuid:
                environment.pop(source.uuid, None)
        else:
            environment[source.uuid] = wire
    return controls


def _lower_controlled_primitive(
    operation: GateOperation,
    builder: Any,
    environment: dict[str, Any],
    controls: list[Any],
    targets: list[Any],
    inverse: bool,
) -> tuple[list[Any], list[Any]]:
    """Synthesize controlled primitives with TKET gates and clean conjunctions.

    Args:
        operation (GateOperation): Primitive gate and optional radian angle.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): Classical parameter wire mapping.
        controls (list[Any]): Nonempty coherent controls.
        targets (list[Any]): Scalar target wires in gate operand order.
        inverse (bool): Whether to emit the adjoint primitive.

    Returns:
        tuple[list[Any], list[Any]]: Updated control and target wires.

    Raises:
        EmitError: If the primitive gate type is unsupported.
    """
    from tket_exts import quantum

    gate = operation.gate_type
    if gate is GateOperationType.Z and len(controls) == len(targets) == 1:
        control, target = builder.add_op(quantum.CZ, controls[0], targets[0])
        return [control], [target]
    phase_angles = {
        GateOperationType.Z: math.pi,
        GateOperationType.S: math.pi / 2,
        GateOperationType.SDG: -math.pi / 2,
        GateOperationType.T: math.pi / 4,
        GateOperationType.TDG: -math.pi / 4,
    }
    if gate in phase_angles or gate in {
        GateOperationType.P,
        GateOperationType.CP,
        GateOperationType.CZ,
    }:
        phase = operation.theta
        if phase is None:
            phase = cast(Value, _literal_value(phase_angles.get(gate, math.pi)))
        wires = _lower_phase_on_controls(
            phase, builder, environment, [*controls, *targets], -1.0 if inverse else 1.0
        )
        return wires[: len(controls)], wires[len(controls) :]
    if gate in {GateOperationType.CX, GateOperationType.TOFFOLI}:
        body = dataclasses.replace(operation, gate_type=GateOperationType.X)
        wires, output = _lower_controlled_primitive(
            body,
            builder,
            environment,
            [*controls, *targets[:-1]],
            [targets[-1]],
            inverse,
        )
        return wires[: len(controls)], [*wires[len(controls) :], *output]
    if gate is GateOperationType.SWAP:
        left, right = targets
        body = dataclasses.replace(operation, gate_type=GateOperationType.X)
        for _ in range(3):
            wires, [right] = _lower_controlled_primitive(
                body, builder, environment, [*controls, left], [right], inverse
            )
            controls, left = wires[:-1], wires[-1]
            left, right = right, left
        return controls, [right, left]
    if gate is GateOperationType.RZZ:
        left, right = builder.add_op(quantum.CX, *targets)
        body = dataclasses.replace(operation, gate_type=GateOperationType.RZ)
        controls, [right] = _lower_controlled_primitive(
            body, builder, environment, controls, [right], inverse
        )
        left, right = builder.add_op(quantum.CX, left, right)
        return controls, [left, right]
    if len(targets) != 1:
        raise EmitError("HUGR controlled primitive target arity mismatch")
    target = targets[0]
    if gate is GateOperationType.X and len(controls) == 2:
        left, right, target = builder.add_op(quantum.toffoli, *controls, target)
        return [left, right], [target]
    if len(controls) > 1:
        updated, ancillas = _compute_control_conjunction(builder, controls)
        [ancillas[-1]], targets = _lower_controlled_primitive(
            operation, builder, environment, [ancillas[-1]], targets, inverse
        )
        return _uncompute_control_conjunction(builder, updated, ancillas), targets
    control = controls[0]
    if gate in {GateOperationType.X, GateOperationType.Y}:
        native = quantum.CX if gate is GateOperationType.X else quantum.CY
        control, target = builder.add_op(native, control, target)
    elif gate is GateOperationType.H:
        angle = cast(Value, _literal_value(math.pi / 4))
        [target] = builder.add_op(
            quantum.Ry, target, _rotation_wire(builder, angle, environment, scale=-1.0)
        )
        control, target = builder.add_op(quantum.CZ, control, target)
        [target] = builder.add_op(
            quantum.Ry, target, _rotation_wire(builder, angle, environment)
        )
    elif gate in {GateOperationType.RX, GateOperationType.RY, GateOperationType.RZ}:
        assert operation.theta is not None
        if gate is GateOperationType.RY:
            [target] = builder.add_op(quantum.Sdg, target)
        if gate is not GateOperationType.RZ:
            [target] = builder.add_op(quantum.H, target)
        rotation = _rotation_wire(
            builder, operation.theta, environment, scale=-1.0 if inverse else 1.0
        )
        control, target = builder.add_op(quantum.CRz, control, target, rotation)
        if gate is not GateOperationType.RZ:
            [target] = builder.add_op(quantum.H, target)
        if gate is GateOperationType.RY:
            [target] = builder.add_op(quantum.S, target)
    else:
        raise EmitError(f"Unsupported controlled HUGR gate: {gate}")
    return [control], [target]


def _lower_binop(
    operation: BinOp,
    builder: Any,
    environment: dict[str, Any],
) -> None:
    """Lower supported floating-point and unsigned arithmetic to HUGR.

    Args:
        operation (BinOp): Qamomile binary arithmetic operation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.

    Raises:
        EmitError: If operand types or operation kind are unsupported.
    """
    kind = operation.kind
    if kind is None:
        raise EmitError("HUGR arithmetic operation has no operation kind")
    if any(isinstance(value.type, FloatType) for value in operation.operands):
        promoted = []
        for value in operation.operands:
            concrete = (
                value.get_const()
                if value.is_constant()
                else environment.get(f"__index__:{value.uuid}")
            )
            if isinstance(value.type, UIntType) and isinstance(concrete, int):
                value = Value(type=FloatType(), name="").with_const(float(concrete))
            promoted.append(value)
        operation = dataclasses.replace(operation, operands=promoted)
    if all(isinstance(value.type, FloatType) for value in operation.operands):
        from hugr import tys
        from hugr.std.float import FLOAT_OPS_EXTENSION, FLOAT_T

        names = {
            BinOpKind.ADD: "fadd",
            BinOpKind.SUB: "fsub",
            BinOpKind.MUL: "fmul",
            BinOpKind.DIV: "fdiv",
            BinOpKind.POW: "fpow",
            BinOpKind.MIN: "fmin",
        }
        extension = FLOAT_OPS_EXTENSION
        arguments = None
        concrete_signature = tys.FunctionType(
            [FLOAT_T, FLOAT_T],
            [FLOAT_T],
        )
    elif all(isinstance(value.type, UIntType) for value in operation.operands):
        from hugr import tys
        from hugr.std.int import INT_OPS_EXTENSION

        INT_T = _hugr_uint_type()

        concrete = []
        for value in operation.operands:
            if value.is_constant():
                concrete.append(int(value.get_const()))
                continue
            known = environment.get(f"__index__:{value.uuid}")
            if not isinstance(known, int):
                break
            concrete.append(known)
        if len(concrete) == 2:
            match operation.kind:
                case BinOpKind.ADD:
                    value = concrete[0] + concrete[1]
                case BinOpKind.SUB:
                    value = concrete[0] - concrete[1]
                case BinOpKind.MUL:
                    value = concrete[0] * concrete[1]
                case BinOpKind.POW:
                    value = concrete[0] ** concrete[1]
                case _:
                    raise EmitError(
                        f"Unsupported HUGR arithmetic operation: {operation.kind}"
                    )
            [wire] = builder.load(_hugr_uint_value(value))
            result = operation.results[0]
            environment[result.uuid] = wire
            environment[f"__index__:{result.uuid}"] = value
            return
        names = {
            BinOpKind.ADD: "iadd",
            BinOpKind.SUB: "isub",
            BinOpKind.MUL: "imul",
            BinOpKind.POW: "ipow",
        }
        extension = INT_OPS_EXTENSION
        arguments = [tys.BoundedNatArg(6)]
        concrete_signature = tys.FunctionType(
            [INT_T, INT_T],
            [INT_T],
        )
    else:
        raise EmitError("HUGR arithmetic operands must share Float or UInt type")
    name = names.get(kind)
    if name is None:
        raise EmitError(f"Unsupported HUGR arithmetic operation: {operation.kind}")
    op = extension.get_op(name).instantiate(
        arguments,
        concrete_signature=concrete_signature,
    )
    [wire] = builder.add_op(
        op,
        _resolve_classical_argument(operation.operands[0], builder, environment),
        _resolve_classical_argument(operation.operands[1], builder, environment),
    )
    result = operation.results[0]
    environment[result.uuid] = wire


def _lower_compop(
    operation: CompOp,
    builder: Any,
    environment: dict[str, Any],
) -> None:
    """Lower Boolean and numeric comparisons to HUGR extensions.

    Mixed operands stay abstract in Qamomile IR. This target converts a Bit to
    the UInt width only for mixed equality, or a UInt to Float only for mixed
    numeric comparisons, immediately before selecting the target operation.

    Args:
        operation (CompOp): Qamomile comparison operation.
        builder (Any): HUGR dataflow builder.
        environment (dict[str, Any]): UUID-to-wire mapping.

    Raises:
        EmitError: If operand types or comparison kind are unsupported.
    """
    if operation.kind is None:
        raise EmitError("HUGR comparison has no comparison kind")

    operands = [
        _resolve_classical_argument(value, builder, environment)
        for value in operation.operands
    ]

    if all(isinstance(value.type, BitType) for value in operation.operands):
        import tket_exts

        name = _BIT_COMPARISON_NAMES.get(operation.kind)
        if name is None:
            raise EmitError("HUGR Bit comparisons support only equality and inequality")
        extension = tket_exts.bool()
        [left] = builder.add_op(
            extension.get_op("make_opaque").instantiate(),
            operands[0],
        )
        [right] = builder.add_op(
            extension.get_op("make_opaque").instantiate(),
            operands[1],
        )
        [opaque_result] = builder.add_op(
            extension.get_op(name).instantiate(),
            left,
            right,
        )
        [wire] = builder.add_op(
            extension.get_op("read").instantiate(),
            opaque_result,
        )
    elif all(isinstance(value.type, UIntType) for value in operation.operands):
        from hugr import tys
        from hugr.std.int import INT_OPS_EXTENSION

        INT_T = _hugr_uint_type()

        name = _UINT_COMPARISON_NAMES.get(operation.kind)
        if name is None:
            raise EmitError(f"Unsupported HUGR UInt comparison: {operation.kind}")
        comparison = INT_OPS_EXTENSION.get_op(name).instantiate(
            list(INT_T.args),
            concrete_signature=tys.FunctionType([INT_T, INT_T], [tys.Bool]),
        )
        [wire] = builder.add_op(comparison, *operands)
    elif all(
        isinstance(value.type, (BitType, UIntType)) for value in operation.operands
    ):
        from hugr import tys
        from hugr.std.int import (
            CONVERSIONS_EXTENSION,
            INT_OPS_EXTENSION,
            int_t,
        )

        name = _UINT_COMPARISON_NAMES.get(operation.kind)
        if name not in {"ieq", "ine"}:
            raise EmitError(
                "HUGR Bit and UInt comparisons support only equality and inequality"
            )
        INT_T = _hugr_uint_type()
        bit_int_type = int_t(0)
        converted = []
        for value, operand in zip(operation.operands, operands, strict=True):
            if isinstance(value.type, BitType):
                from_bool = CONVERSIONS_EXTENSION.get_op("ifrombool").instantiate()
                [operand] = builder.add_op(from_bool, operand)
                widen = INT_OPS_EXTENSION.get_op("iwiden_u").instantiate(
                    [*bit_int_type.args, *INT_T.args],
                    concrete_signature=tys.FunctionType([bit_int_type], [INT_T]),
                )
                [operand] = builder.add_op(widen, operand)
            converted.append(operand)
        comparison = INT_OPS_EXTENSION.get_op(name).instantiate(
            list(INT_T.args),
            concrete_signature=tys.FunctionType([INT_T, INT_T], [tys.Bool]),
        )
        [wire] = builder.add_op(comparison, *converted)
    elif all(
        isinstance(value.type, (UIntType, FloatType)) for value in operation.operands
    ):
        from hugr import tys
        from hugr.std.float import FLOAT_OPS_EXTENSION, FLOAT_T
        from hugr.std.int import CONVERSIONS_EXTENSION

        INT_T = _hugr_uint_type()

        converted = []
        for value, operand in zip(operation.operands, operands, strict=True):
            if isinstance(value.type, UIntType):
                conversion = CONVERSIONS_EXTENSION.get_op("convert_u").instantiate(
                    list(INT_T.args),
                    concrete_signature=tys.FunctionType([INT_T], [FLOAT_T]),
                )
                [operand] = builder.add_op(conversion, operand)
            converted.append(operand)
        name = _FLOAT_COMPARISON_NAMES.get(operation.kind)
        if name is None:
            raise EmitError(f"Unsupported HUGR numeric comparison: {operation.kind}")
        comparison = FLOAT_OPS_EXTENSION.get_op(name).instantiate()
        [wire] = builder.add_op(comparison, *converted)
    else:
        raise EmitError("HUGR comparison operands must both be Bit or numeric handles")

    environment[operation.results[0].uuid] = wire
