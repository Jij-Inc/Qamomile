"""Keep two-qubit gates of shot-reading H2 programs outside conditional blocks.

H2 hardware returned results uncorrelated with the input when every gate of a
shot-reading program sat inside the shot-range guard's conditional block. The
H2 preparation now runs the body on every shot and only selects recorded
values by the range check. These tests compare the generated QIR with the
v0.15.2 guarded layout, which is rebuilt here as a fixed reference.
"""

from __future__ import annotations

import pytest

import qamomile.circuit as qmc
from qamomile.hugr import HugrExecutor, HugrTranspiler, SeleneExecutionOptions
from qamomile.hugr._runtime import prepare_execution

pytest.importorskip("hugr")
pytest.importorskip("tket_exts")
pytest.importorskip("hugr_qir.hugr_to_qir")
pyqir = pytest.importorskip("pyqir")
pytest.importorskip("llvmlite.binding")

from qamomile.hugr import _shot_range  # noqa: E402
from qamomile.hugr._nexus import _H2_SHOT_ORIGIN, _prepare_h2_qir  # noqa: E402
from qamomile.hugr._qir import to_h2_qir  # noqa: E402
from qamomile.hugr._shot_range import (  # noqa: E402
    SHOT_SUCCESS_TAG,
    normalize_h2_shots,
    prepare_h2_shot_range,
)
from tests.hugr.test_h2_shot_execution import _QirExecution  # noqa: E402

pytestmark = pytest.mark.hugr

_SHOTS = 4
_THETA = 0.7
# Logical shot k prepares _INPUTS[k] and flips the readout by _MASKS[k]. Each
# word holds qubit i in bit i, as the experiment's packed tables do.
_INPUTS = [0b101, 0b011, 0b000, 0b110]
_MASKS = [0b000, 0b001, 0b110, 0b011]
# Source-level RZZ/CZ gates per evolution. The converter may emit more native
# two-qubit calls than this, so tests use it as a lower bound.
_TWO_QUBIT_GATES = 6


@qmc.qkernel
def _zz_only(q: qmc.Vector[qmc.Qubit]) -> qmc.Vector[qmc.Qubit]:
    q[0], q[1] = qmc.rzz(q[0], q[1], _THETA)
    q[1], q[2] = qmc.rzz(q[1], q[2], _THETA)
    q[0], q[2] = qmc.rzz(q[0], q[2], _THETA)
    q[0], q[1] = qmc.rzz(q[0], q[1], _THETA)
    q[1], q[2] = qmc.rzz(q[1], q[2], _THETA)
    q[0], q[2] = qmc.rzz(q[0], q[2], _THETA)
    return q


@qmc.qkernel
def _echo(q: qmc.Vector[qmc.Qubit]) -> qmc.Vector[qmc.Qubit]:
    q = qmc.h(q)
    q[0], q[1] = qmc.rzz(q[0], q[1], _THETA)
    q[1], q[2] = qmc.cz(q[1], q[2])
    q[0], q[2] = qmc.rzz(q[0], q[2], _THETA)
    q[0], q[2] = qmc.rzz(q[0], q[2], -_THETA)
    q[1], q[2] = qmc.cz(q[1], q[2])
    q[0], q[1] = qmc.rzz(q[0], q[1], -_THETA)
    q = qmc.h(q)
    return q


@qmc.qkernel
def _prepare_input(q: qmc.Vector[qmc.Qubit], word: qmc.UInt) -> qmc.Vector[qmc.Qubit]:
    if word >= 4:
        q[2] = qmc.x(q[2])
        word = word - 4
    if word >= 2:
        q[1] = qmc.x(q[1])
        word = word - 2
    if word >= 1:
        q[0] = qmc.x(q[0])
    return q


@qmc.qkernel
def _apply_mask(q: qmc.Vector[qmc.Qubit], word: qmc.UInt) -> qmc.Vector[qmc.Qubit]:
    if word >= 4:
        q[2] = qmc.x(q[2])
        word = word - 4
    if word >= 2:
        q[1] = qmc.x(q[1])
        word = word - 2
    if word >= 1:
        q[0] = qmc.x(q[0])
    return q


@qmc.qkernel
def _table_mask_zz(
    masks: qmc.Vector[qmc.UInt],
) -> tuple[qmc.Bit, qmc.Bit, qmc.Bit]:
    q = qmc.qubit_array(3, "q")
    q[0] = qmc.x(q[0])
    q[2] = qmc.x(q[2])
    q = _zz_only(q)
    q = _apply_mask(q, masks[qmc.get_current_shot()])
    return qmc.measure(q[0]), qmc.measure(q[1]), qmc.measure(q[2])


@qmc.qkernel
def _table_mask_echo(
    masks: qmc.Vector[qmc.UInt],
) -> tuple[qmc.Bit, qmc.Bit, qmc.Bit]:
    q = qmc.qubit_array(3, "q")
    q[0] = qmc.x(q[0])
    q[2] = qmc.x(q[2])
    q = _echo(q)
    q = _apply_mask(q, masks[qmc.get_current_shot()])
    return qmc.measure(q[0]), qmc.measure(q[1]), qmc.measure(q[2])


@qmc.qkernel
def _table_input_mask_zz(
    inputs: qmc.Vector[qmc.UInt], masks: qmc.Vector[qmc.UInt]
) -> tuple[qmc.Bit, qmc.Bit, qmc.Bit]:
    q = qmc.qubit_array(3, "q")
    shot = qmc.get_current_shot()
    q = _prepare_input(q, inputs[shot])
    q = _zz_only(q)
    q = _apply_mask(q, masks[shot])
    return qmc.measure(q[0]), qmc.measure(q[1]), qmc.measure(q[2])


@qmc.qkernel
def _table_input_mask_echo(
    inputs: qmc.Vector[qmc.UInt], masks: qmc.Vector[qmc.UInt]
) -> tuple[qmc.Bit, qmc.Bit, qmc.Bit]:
    q = qmc.qubit_array(3, "q")
    shot = qmc.get_current_shot()
    q = _prepare_input(q, inputs[shot])
    q = _echo(q)
    q = _apply_mask(q, masks[shot])
    return qmc.measure(q[0]), qmc.measure(q[1]), qmc.measure(q[2])


@qmc.qkernel
def _compare_input_mask_zz() -> tuple[qmc.Bit, qmc.Bit, qmc.Bit]:
    """Select words by shot comparisons, without a runtime table index."""
    q = qmc.qubit_array(3, "q")
    shot = qmc.get_current_shot()
    if shot < 2:
        if shot < 1:
            word = qmc.uint(0b101)
        else:
            word = qmc.uint(0b011)
    else:
        if shot < 3:
            word = qmc.uint(0b000)
        else:
            word = qmc.uint(0b110)
    q = _prepare_input(q, word)
    q = _zz_only(q)
    if shot < 2:
        if shot < 1:
            mask = qmc.uint(0b000)
        else:
            mask = qmc.uint(0b001)
    else:
        if shot < 3:
            mask = qmc.uint(0b110)
        else:
            mask = qmc.uint(0b011)
    q = _apply_mask(q, mask)
    return qmc.measure(q[0]), qmc.measure(q[1]), qmc.measure(q[2])


@qmc.qkernel
def _compare_input_mask_echo() -> tuple[qmc.Bit, qmc.Bit, qmc.Bit]:
    """Select words by shot comparisons, without a runtime table index."""
    q = qmc.qubit_array(3, "q")
    shot = qmc.get_current_shot()
    if shot < 2:
        if shot < 1:
            word = qmc.uint(0b101)
        else:
            word = qmc.uint(0b011)
    else:
        if shot < 3:
            word = qmc.uint(0b000)
        else:
            word = qmc.uint(0b110)
    q = _prepare_input(q, word)
    q = _echo(q)
    if shot < 2:
        if shot < 1:
            mask = qmc.uint(0b000)
        else:
            mask = qmc.uint(0b001)
    else:
        if shot < 3:
            mask = qmc.uint(0b110)
        else:
            mask = qmc.uint(0b011)
    q = _apply_mask(q, mask)
    return qmc.measure(q[0]), qmc.measure(q[1]), qmc.measure(q[2])


@qmc.qkernel
def _no_shot_zz() -> tuple[qmc.Bit, qmc.Bit, qmc.Bit]:
    q = qmc.qubit_array(3, "q")
    q[0] = qmc.x(q[0])
    q = _zz_only(q)
    return qmc.measure(q[0]), qmc.measure(q[1]), qmc.measure(q[2])


# (kernel, fixed input word or None for a selected input, uses a table proof)
_PROGRAMS = {
    "table-mask-zz": (_table_mask_zz, 0b101, True),
    "table-mask-echo": (_table_mask_echo, 0b101, True),
    "table-input-mask-zz": (_table_input_mask_zz, None, True),
    "table-input-mask-echo": (_table_input_mask_echo, None, True),
    "compare-input-mask-zz": (_compare_input_mask_zz, None, False),
    "compare-input-mask-echo": (_compare_input_mask_echo, None, False),
}


def _prepared(name):
    kernel, _, _ = _PROGRAMS[name]
    bindings = {}
    if name.startswith("table-input"):
        bindings = {"inputs": _INPUTS, "masks": _MASKS}
    elif name.startswith("table-mask"):
        bindings = {"masks": _MASKS}
    program = HugrTranspiler().transpile(
        kernel,
        parameters=list(bindings),
        parameter_shapes={key: (len(value),) for key, value in bindings.items()},
    )
    return prepare_execution(program._compiled, bindings)


def _h2_package(name, origin=_H2_SHOT_ORIGIN, shots=_SHOTS):
    prepared = _prepared(name)
    _, _, table = _PROGRAMS[name]
    prepare = prepare_h2_shot_range if table else normalize_h2_shots
    package, guarded = prepare(prepared.package, shots, origin)
    assert guarded
    return prepared, package


def _v0_15_2_guard(graph, origin, shots):
    """Rebuild the v0.15.2 layout that calls the body inside the range branch."""
    import tket_exts
    from hugr import ops, tys, val
    from hugr.build import Module
    from hugr.build.dfg import Dfg

    from qamomile.hugr.lowerer import _hugr_uint_type

    binary, integer = _shot_range._binary, _shot_range._integer
    for node, data in list(graph.nodes()):
        if _shot_range._name(data.op) != _shot_range._SHOT_OP:
            continue
        consumers = list(graph.linked_ports(node.out(0)))
        for consumer in reversed(consumers):
            graph.delete_link(node.out(0), consumer)
        builder = Dfg._new_existing(graph, data.parent)
        normalized = binary(builder, "isub", node.out(0), integer(builder, origin))
        for consumer in consumers:
            graph.add_link(normalized, consumer)
    original = next(
        node
        for node, data in graph.nodes()
        if isinstance(data.op, ops.FuncDefn) and data.op.f_name == "main"
    )
    signature = graph[original].op
    outputs = _shot_range._take_bool_outputs(graph, original)
    signature.f_name = "_qamomile_h2_shot_body"
    signature.visibility = "Private"
    uint = _hugr_uint_type()
    entry = Module(graph).define_function("main", [], [uint], visibility="Public")
    raw = entry.add_op(
        tket_exts.qsystem_utils()
        .get_op("GetCurrentShot")
        .instantiate(concrete_signature=tys.FunctionType([], [uint]))
    )[0]
    lower = binary(entry, "ige_u", raw, integer(entry, origin), tys.Bool)
    predicate = entry.add_if(lower, raw)
    predicate.set_outputs(
        binary(
            predicate,
            "ilt_u",
            predicate.inputs()[0],
            integer(predicate, origin + shots),
            tys.Bool,
        )
    )
    below = predicate.add_else()
    below.set_outputs(below.load(val.FALSE)[0])
    body = entry.add_if(predicate.conditional_node[0])
    call = body.call(original)
    body.add_state_order(body.input_node, call)
    body.add_state_order(call, body.output_node)
    body.set_outputs(
        integer(body, 0),
        body.load(val.TRUE)[0],
        *(call[index] for index in range(len(outputs))),
    )
    failed = body.add_else()
    failed.set_outputs(
        integer(failed, 1),
        failed.load(val.FALSE)[0],
        *(failed.load(val.FALSE)[0] for _ in outputs),
    )
    previous = body.conditional_node
    for index, (operation, _) in enumerate(outputs):
        recorded = entry.add_op(operation, body.conditional_node[index + 2])
        entry.add_state_order(previous, recorded)
        previous = recorded
    marker = entry.add_op(
        tket_exts.result.result_bool(SHOT_SUCCESS_TAG), body.conditional_node[1]
    )
    entry.add_state_order(previous, marker)
    entry.add_state_order(marker, entry.output_node)
    entry.set_outputs(body.conditional_node[0])
    graph.entrypoint = entry.parent_node
    graph[graph.module_root].metadata[_shot_range._GUARD_KEY] = {
        "origin": origin,
        "shots": shots,
    }


def _reference_qir(name, monkeypatch, origin=_H2_SHOT_ORIGIN):
    with monkeypatch.context() as patch:
        patch.setattr(_shot_range, "_guard", _v0_15_2_guard)
        return to_h2_qir(_h2_package(name, origin)[1])[0]


def _entry_blocks(bitcode):
    """Return the only defined function's blocks and those every run reaches."""
    module = pyqir.Module.from_bitcode(pyqir.Context(), bitcode)
    defined = [function for function in module.functions if function.basic_blocks]
    assert len(defined) == 1, [function.name for function in defined]
    blocks = list(defined[0].basic_blocks)
    names = [block.name for block in blocks]
    successors = {
        block.name: [target.name for target in block.terminator.successors]
        for block in blocks
    }
    predecessors = {name: [] for name in names}
    for name, targets in successors.items():
        for target in targets:
            predecessors[target].append(name)
    dominators = {name: set(names) for name in names}
    dominators[names[0]] = {names[0]}
    changed = True
    while changed:
        changed = False
        for name in names[1:]:
            incoming = [dominators[source] for source in predecessors[name]]
            updated = {name} | (set.intersection(*incoming) if incoming else set())
            if updated != dominators[name]:
                dominators[name], changed = updated, True
    exits = [name for name in names if not successors[name]]
    unconditional = set.intersection(*(dominators[name] for name in exits))
    return blocks, unconditional


def _qis_calls(block):
    for instruction in block.instructions:
        if isinstance(instruction, pyqir.Call) and instruction.callee.name.startswith(
            "__quantum__qis__"
        ):
            yield instruction


def _is_two_qubit(call):
    name = call.callee.name
    if name in ("__quantum__qis__mz__body", "__quantum__qis__mresetz__body"):
        return False
    pointers = [arg for arg in call.args if isinstance(arg.type, pyqir.PointerType)]
    return len(pointers) >= 2


def _two_qubit_layout(bitcode):
    """Count two-qubit gate calls in unconditional and conditional blocks."""
    blocks, unconditional = _entry_blocks(bitcode)
    counts = {"unconditional": 0, "conditional": 0}
    for block in blocks:
        key = "unconditional" if block.name in unconditional else "conditional"
        counts[key] += sum(_is_two_qubit(call) for call in _qis_calls(block))
    return counts


def _conditional_one_qubit_flips(bitcode):
    blocks, unconditional = _entry_blocks(bitcode)
    return sum(
        call.callee.name == "__quantum__qis__phasedx__body"
        for block in blocks
        if block.name not in unconditional
        for call in _qis_calls(block)
    )


@pytest.mark.parametrize("name", list(_PROGRAMS))
def test_no_two_qubit_gate_is_inside_a_conditional_block(name, monkeypatch):
    fixed = to_h2_qir(_h2_package(name)[1])[0]
    assert _two_qubit_layout(fixed)["conditional"] == 0
    assert _two_qubit_layout(fixed)["unconditional"] >= _TWO_QUBIT_GATES
    # Shot-selected one-qubit flips may remain conditional.
    assert _conditional_one_qubit_flips(fixed) > 0
    # The analysis detects the v0.15.2 layout that failed on H2 hardware.
    reference = _two_qubit_layout(_reference_qir(name, monkeypatch))
    assert reference["unconditional"] == 0
    assert reference["conditional"] >= _TWO_QUBIT_GATES


# Two input words in contiguous shots collapse the input selection to one
# predicate. With hugr-qir's default optimization ("aggressive") LLVM then
# duplicated the whole evolution into both arms of that branch; the H2-2E
# compiler rejected such a program on 2026-12-01.
_CONTIGUOUS_INPUTS = [0b101, 0b101, 0b010, 0b010]


def _contiguous_qir(kernel, opt_level=None, monkeypatch=None):
    from qamomile.hugr import _qir

    bindings = {"inputs": _CONTIGUOUS_INPUTS, "masks": _MASKS}
    program = HugrTranspiler().transpile(
        kernel,
        parameters=list(bindings),
        parameter_shapes={key: (len(value),) for key, value in bindings.items()},
    )
    prepared = prepare_execution(program._compiled, bindings)
    package, guarded = prepare_h2_shot_range(prepared.package, _SHOTS, _H2_SHOT_ORIGIN)
    assert guarded
    if opt_level is None:
        return to_h2_qir(package)[0]
    with monkeypatch.context() as patch:
        patch.setattr(_qir, "H2_QIR_OPT_LEVEL", opt_level)
        return to_h2_qir(package)[0]


@pytest.mark.parametrize("kernel", [_table_input_mask_zz, _table_input_mask_echo])
def test_contiguous_inputs_keep_two_qubit_gates_unconditional(kernel, monkeypatch):
    qircheck = pytest.importorskip("quantinuum_qircheck.api").qircheck
    fixed = _contiguous_qir(kernel)
    layout = _two_qubit_layout(fixed)
    assert layout["conditional"] == 0
    assert layout["unconditional"] >= _TWO_QUBIT_GATES - 1
    qircheck(fixed)
    # The analysis detects the duplication under the converter's default.
    duplicated = _two_qubit_layout(_contiguous_qir(kernel, "aggressive", monkeypatch))
    assert duplicated["unconditional"] == 0
    assert duplicated["conditional"] >= 2 * (_TWO_QUBIT_GATES - 1)


@pytest.mark.parametrize("kernel", [_table_input_mask_zz, _table_input_mask_echo])
def test_contiguous_inputs_run_the_same_gates_as_the_aggressive_build(
    kernel, monkeypatch
):
    fixed = _QirExecution(_contiguous_qir(kernel))
    aggressive = _QirExecution(_contiguous_qir(kernel, "aggressive", monkeypatch))
    for raw in range(_H2_SHOT_ORIGIN, _H2_SHOT_ORIGIN + _SHOTS):
        actual_code, actual = fixed.run(raw)
        expected_code, expected = aggressive.run(raw)
        assert actual_code == expected_code == 0
        assert actual.operations == expected.operations, raw
        assert actual.outputs == expected.outputs, raw


def test_h2_conversion_passes_the_less_optimization_level(monkeypatch):
    import hugr_qir.hugr_to_qir as converter

    from qamomile.hugr import _qir

    seen = {}
    original = converter.hugr_to_qir

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(converter, "hugr_to_qir", spy)
    to_h2_qir(_h2_package("table-input-mask-zz")[1])
    assert _qir.H2_QIR_OPT_LEVEL == "less"
    assert seen["opt_level"] == "less"


@pytest.mark.parametrize("name", list(_PROGRAMS))
def test_in_range_shots_match_the_v0_15_2_gate_sequence_and_records(name, monkeypatch):
    origin = _H2_SHOT_ORIGIN
    fixed = _QirExecution(to_h2_qir(_h2_package(name)[1])[0])
    reference = _QirExecution(_reference_qir(name, monkeypatch))
    for raw in range(origin, origin + _SHOTS):
        actual_code, actual = fixed.run(raw)
        expected_code, expected = reference.run(raw)
        assert actual_code == expected_code == 0
        assert actual.operations == expected.operations, raw
        assert actual.outputs == expected.outputs, raw
        assert actual.outputs[-1] == (SHOT_SUCCESS_TAG, True)
    logical_zero = fixed.run(origin)[1].operations
    for raw in (origin - 1, origin + _SHOTS, (1 << 64) - 1):
        actual_code, actual = fixed.run(raw)
        expected_code, expected = reference.run(raw)
        assert actual_code == expected_code == 1
        assert actual.outputs == expected.outputs, raw
        assert actual.outputs[-1] == (SHOT_SUCCESS_TAG, False)
        assert not any(value for _, value in actual.outputs)
        # v0.15.2 skipped the body. The fix runs it as logical shot 0.
        assert expected.operations == []
        assert actual.operations == logical_zero


@pytest.mark.parametrize("name", list(_PROGRAMS))
def test_fixed_qir_passes_the_h2_qir_checker(name):
    qircheck = pytest.importorskip("quantinuum_qircheck.api").qircheck
    bitcode = to_h2_qir(_h2_package(name)[1])[0]
    module = pyqir.Module.from_bitcode(pyqir.Context(), bitcode)
    assert module.verify() is None
    qircheck(bitcode)
    assert "@llvm." not in str(module)


def _expected_records(name, prepared, origin, shots):
    _, fixed_input, _ = _PROGRAMS[name]
    records = []
    for raw in range(shots):
        logical = raw - origin
        record = {tag: False for tag in prepared.output_tags}
        if 0 <= logical < _SHOTS:
            word = fixed_input if fixed_input is not None else _INPUTS[logical]
            observed = word ^ _MASKS[logical]
            record = {
                tag: bool(observed >> bit & 1)
                for bit, tag in enumerate(prepared.output_tags)
            }
        record[SHOT_SUCCESS_TAG] = 0 <= logical < _SHOTS
        records.append(record)
    return records


@pytest.mark.parametrize("name", list(_PROGRAMS))
@pytest.mark.parametrize("origin", [0, 1])
def test_selene_returns_the_input_through_the_h2_package(name, origin):
    """Selene counts shots from 0, so origin 1 also runs one out-of-range shot."""
    pytest.importorskip("selene_sim")
    shots = _SHOTS + origin
    prepared, package = _h2_package(name, origin, _SHOTS)
    executor = HugrExecutor("selene", options=SeleneExecutionOptions(seed=11))
    records = executor.submit(package, shots).result()
    normalized = [{tag: bool(value) for tag, value in r.items()} for r in records]
    assert normalized == _expected_records(name, prepared, origin, shots)
    original = executor.submit(prepared.package, _SHOTS).result()
    assert [{tag: bool(r[tag]) for tag in prepared.output_tags} for r in original] == [
        {tag: record[tag] for tag in prepared.output_tags}
        for record in _expected_records(name, prepared, 0, _SHOTS)
    ]


def test_program_without_shot_reads_keeps_its_unguarded_qir():
    prepared = prepare_execution(HugrTranspiler().compile(_no_shot_zz))
    package, guarded = normalize_h2_shots(prepared.package, _SHOTS, _H2_SHOT_ORIGIN)
    assert package is prepared.package
    assert guarded is False
    bitcode, context = _prepare_h2_qir(prepared.package, _SHOTS, _H2_SHOT_ORIGIN)
    assert bitcode == to_h2_qir(prepared.package)[0]
    assert "shot_success_tag" not in context
    assert "shot_origin" not in context
    layout = _two_qubit_layout(bitcode)
    assert layout["conditional"] == 0
    assert layout["unconditional"] == _TWO_QUBIT_GATES
    blocks, _ = _entry_blocks(bitcode)
    angles = [
        call.args[0].value
        for block in blocks
        for call in _qis_calls(block)
        if call.callee.name == "__quantum__qis__rzz__body"
    ]
    assert angles == pytest.approx([_THETA] * _TWO_QUBIT_GATES)
