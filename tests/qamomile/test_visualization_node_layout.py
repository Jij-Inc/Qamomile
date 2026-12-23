"""Check visible label rows and the boundaries of nested operations."""

import re
from xml.etree import ElementTree as ET

import pytest

import qamomile as qm
from qamomile.visualization import draw


@pytest.mark.parametrize(
    "module_name, record, caption",
    [
        ("m", "Pair", "m.Pair[Q[Bit], Q[Bit]]"),
        ("sample", "Pair", "…Pair[Q[Bit], Q[Bit]]"),
        ("Pairing.tools.module", "P", "…P[Q[Bit], Q[Bit]]"),
        ("sample", "N" + "i" * 48, "…N" + "i" * 48 + "[Q[Bit], Q[Bit]]"),
        ("example.quantum.records", "Pair", "…Pair[Q[Bit], Q[Bit]]"),
        (
            "example.quantum.records",
            "QuantumRegister",
            "…QuantumRegister[Q[Bit], Q[Bit]]",
        ),
    ],
)
def test_wire_label_keeps_the_declared_record_name(module_name, record, caption):
    """Short type labels retain their module and longer labels retain their record name."""
    program = qm.build_source(
        f"""
from typing import NamedTuple
import qamomile as qm
class {record}(NamedTuple):
    first: qm.Q[qm.Bit]
    second: qm.Q[qm.Bit]
@qm.qkernel
def flip(pair: {record}) -> {record}:
    first, second = pair
    return {record}(qm.x(first), second)
""",
        module_name=module_name,
    ).specialize("flip")
    root = ET.fromstring(draw(program).to_svg())
    typed_labels = [
        g.findtext("{*}text")
        for g in root.findall('.//{*}g[@data-edge="dataflow"]/{*}g')
        if g.findtext("{*}title") == f"{module_name}.{record}[Q[Bit], Q[Bit]]"
    ]
    assert typed_labels and all(label == caption for label in typed_labels)


def test_mixed_measurement_wire_keeps_shot_and_quantum_types_as_siblings():
    """The visible abbreviation retains tuple separators and balanced type arguments."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[2]]:
    state = qm.qubits(2)
    bit, state = qm.measure_z(state, target=0)
    if bit:
        state = qm.x(state, target=1)
    return qm.measure(state)
""").specialize("sample")
    root = ET.fromstring(draw(program).to_svg())
    full = "tuple[Shot[Bit], Q[Bits[2]]]"
    labels = [
        group.findtext("{*}text")
        for group in root.findall('.//{*}g[@data-edge="dataflow"]/{*}g')
        if group.findtext("{*}title") == full
    ]
    assert labels and set(labels) == {"tuple[Shot[Bit], Q[…]]"}


@pytest.mark.parametrize(
    "argument, width, expected",
    [
        ("pair", 1, "tuple[Q[Bit], Q[Bits[1]]]"),
        ("pair", 17, "tuple[Q[Bit], Q[Bits[…]]]"),
        ("REGISTER_PAIR_FROM_SOURCE", 17, "tuple[Q[Bit], Q[Bits[17]]]"),
    ],
)
def test_wire_caption_uses_the_width_available_below_its_value_name(
    argument, width, expected
):
    """A whole register width remains visible wherever the wire already has room."""
    typ = f"tuple[qm.Q[qm.Bit], qm.Q[qm.Bits[{width}]]]"
    program = qm.build_source(f"""
import qamomile as qm
@qm.qkernel
def sample({argument}: {typ}) -> {typ}:
    return {argument}
""").specialize("sample")
    root = ET.fromstring(draw(program).to_svg())
    full = f"tuple[Q[Bit], Q[Bits[{width}]]]"
    labels = [
        group.findtext("{*}text")
        for group in root.findall('.//{*}g[@data-edge="dataflow"]/{*}g')
        if group.findtext("{*}title") == full
    ]
    assert labels and set(labels) == {expected}


def test_short_vector_wire_keeps_its_element_type_and_known_length():
    """A short typed vector still shows its known dimension even with two digits."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def rotate(angles: qm.Param[qm.Vector[qm.Real, 24]]) -> qm.Shot[qm.Bit]:
    state = qm.ry(qm.prepare(0), angles[0])
    return qm.measure(state)
""").specialize("rotate")
    root = ET.fromstring(draw(program).to_svg())
    full = "Param[Vector[Real, 24]]"
    labels = [
        group.findtext("{*}text")
        for group in root.findall('.//{*}g[@data-edge="dataflow"]/{*}g')
        if group.findtext("{*}title") == full
    ]
    assert labels and set(labels) == {full}


@pytest.mark.parametrize(
    "label, caption",
    [
        ("tuple[Q[Bit], Q[Bits[1]]]", "tuple[Q[Bit], Q[Bits[1]]]"),
        ("tuple[Q[Bits[7]], Q[Bits[1]]]", "tuple[Q[Bits[7]], Q[…]]"),
        ("tuple[Int, Int, Int, Int]", "tuple[Int, Int, Int, Int]"),
        ("tuple[Int, Int, Int, Bool]", "tuple[Int, …, Bool]"),
        ("tuple[tuple[Int], Bool, Int, …]", "tuple[tuple[Int], …]"),
        ("tuple[…, Bool, Int, tuple[Int]]", "tuple[…, tuple[Int]]"),
        ("tuple[…, Bool, Int, Bool, Int, …]", "tuple[…]"),
        ("Param[Vector[Real, layers]]", "Param[Vector[…]]"),
        ("tuple[Q[Bits[2]], tuple[Q[Bit], …", "tuple[…]"),
    ],
)
def test_type_abbreviations_hide_whole_members_or_argument_lists(label, caption):
    """Wide and previously truncated types never lose a closing delimiter."""
    from qamomile.visualization._render import _wire_type_caption

    assert _wire_type_caption(label) == caption


@pytest.mark.parametrize("classical", ["expressions", "expanded"])
def test_unused_tuple_keeps_its_node_and_explains_its_missing_output(classical):
    """The capture tuple remains visible after its angle is folded into the gate."""
    from qamomile.stdlib import uniformly_controlled_ry

    rotation = uniformly_controlled_ry((0.2,)).specialize()
    root = ET.fromstring(draw(rotation, classical=classical).to_svg())
    markers = [
        g.get("data-opcode")
        for g in root.findall(".//{*}g[@data-opcode]")
        if "Result unused" in [t.text for t in g.findall("{*}g/{*}text")]
    ]
    assert markers == ["qcore.tuple"]


def test_external_declaration_identifies_why_the_body_is_empty():
    """An opaque entrypoint shows what its kernel declaration provides."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel(kind="unitary")
def oracle(target: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[1]]: ...
""").specialize("oracle")
    root = ET.fromstring(draw(program).to_svg())
    declaration = root.find('.//{*}g[@data-opcode="external"]')
    labels = [t.text for t in declaration.findall("{*}g/{*}text")]
    assert "External declaration" in labels and "Signature only" in labels


def test_folded_loop_reserves_rows_for_literals_and_explanation():
    """The loop header and both footer lines fit inside the folded box."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def sample(width: qm.Const[qm.Int]) -> qm.Shot[qm.Bits[width]]:
    state = qm.qubits(width)
    for target in range(0, width, 2):
        state = qm.h(state, target=target)
    return qm.measure(state)
""").specialize("sample", width=5)
    root = ET.fromstring(draw(program, loops="folded").to_svg())
    loop = root.find('.//{*}g[@data-opcode="qcore.for"]')
    labels = {t.text: t for t in loop.findall("{*}g/{*}text")}
    assert "for target in range(0, width, 2)" in labels
    arguments, folded = labels["args: 0, 2"], labels["Body folded"]
    assert float(folded.get("y")) - float(arguments.get("y")) > float(
        arguments.get("font-size")
    )
    rect = loop.find("{*}rect")
    assert float(folded.get("y")) < float(rect.get("height"))


def test_phase_gate_leaves_room_for_its_numeric_argument():
    """The argument under a gate fits even when its name is only one letter."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def phase(q: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[1]]:
    return qm.p(q, 2.356194490192345)
""").specialize("phase")
    root = ET.fromstring(draw(program).to_svg())
    gate = root.find('.//{*}g[@data-opcode="quantum.p"]')
    args = next(t for t in gate.findall("{*}g/{*}text") if t.text.startswith("args:"))
    assert args.text == "args: ≈2.35619"
    assert "args: 2.356194490192345" in [t.text for t in gate.findall("{*}g/{*}title")]
    # Reserve half an em per character and the same padding at both ends.
    padding = float(args.get("x"))
    assert float(gate.find("{*}rect").get("width")) >= (
        len(args.text) * float(args.get("font-size")) / 2 + 2 * padding
    )


@pytest.mark.parametrize(
    "angle, caption", [("1e-300", "1e-300"), ("3.141592653589793", "≈3.14159")]
)
def test_indexed_rotation_preserves_each_numeric_argument(angle, caption):
    """Each argument stays readable even for very small finite real constants."""
    program = qm.build_source(f"""
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[2]]:
    q = qm.ry(qm.qubits(2), {angle}, target=1)
    return qm.measure(q)
""").specialize("sample")
    gate = ET.fromstring(draw(program).to_svg()).find(
        './/{*}g[@data-opcode="quantum.ry"]'
    )
    labels = [
        (g.findtext("{*}text"), g.findtext("{*}title")) for g in gate.findall("{*}g")
    ]
    assert (f"args: {caption}, 1", f"args: {angle}, 1") in labels


def test_branch_keeps_independent_interfaces_and_shared_results_traceable():
    """Arms share tracks for the same boundary value only, including at joins."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def sample() -> tuple[qm.Shot[qm.Bit], qm.Shot[qm.Bit]]:
    flag = qm.measure(qm.prepare(1))
    a = qm.prepare(0)
    b = qm.prepare(0)
    if flag:
        a = qm.h(a)
        b = qm.x(b)
    else:
        a = qm.z(a)
        b = qm.y(b)
    return qm.measure(a), qm.measure(b)
""").specialize("sample")
    root = ET.fromstring(draw(program).to_svg())
    branch = root.find('.//{*}g[@data-opcode="qcore.if"]')
    crossing_width = float(
        branch.find('{*}path[@pointer-events="none"]').get("stroke-width")
    )
    dashes = root.find('.//{*}g[@data-quantum="false"]/{*}path[@stroke-dasharray]')
    stroke, gap = map(float, dashes.get("stroke-dasharray").split())
    for selection, value_id in [
        ("dataflow", "data-value"),
        ("result-binding", "data-result-value"),
    ]:
        tracks = {}
        pin_coordinates = set()
        for edge in branch.findall(f'{{*}}g[@data-edge="{selection}"]'):
            start, bend, end_bend, finish = re.findall(
                r"[ML]([-\d.]+),([-\d.]+)", edge.find("{*}path").get("d")
            )
            assert bend[0] == end_bend[0]
            assert start[1] == bend[1] and finish[1] == end_bend[1]
            tracks.setdefault(edge.get(value_id), []).append(float(bend[0]))
            pin_coordinates.update([float(start[0]), float(finish[0])])
        assert len(tracks) == 2
        assert all(len(uses) == 2 and uses[0] == uses[1] for uses in tracks.values())
        left, right = sorted(uses[0] for uses in tracks.values())
        assert right - left - crossing_width >= stroke + gap + stroke
        rim = branch.find('{*}g[@role="button"]/{*}circle')
        pin_edge = float(rim.get("r")) + float(rim.get("stroke-width", "1")) / 2
        nearest = min(
            abs(pin - track) for pin in pin_coordinates for track in (left, right)
        )
        assert nearest - pin_edge - crossing_width / 2 >= stroke + gap + stroke
        for identifier, uses in tracks.items():
            junction = branch.find(
                f'{{*}}circle[@data-value="{identifier}"][@data-junction="true"]'
            )
            assert float(junction.get("cx")) == uses[0]


@pytest.mark.parametrize(
    ("then_operation", "else_operation"),
    [("qm.x(target)", "target"), ("target", "qm.x(target)")],
)
def test_short_alternative_routes_beyond_all_siblings_before_joining(
    then_operation, else_operation
):
    """Both arms remain visible up to their shared output at the parent boundary."""
    source = f"""
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bit]:
    condition = qm.measure(qm.prepare(1))
    target = qm.prepare(0)
    if condition:
        target = {then_operation}
    else:
        target = {else_operation}
    return qm.measure(target)
"""
    root = ET.fromstring(draw(qm.build_source(source).specialize("sample")).to_svg())
    branch = root.find('.//{*}g[@data-opcode="qcore.if"]')
    bindings = branch.findall("{*}g[@data-result-value]")
    assert len(bindings) == 2
    short, long = sorted(bindings, key=lambda g: float(g.get("data-from-x")))
    rejoin_x = float(long.get("data-from-x"))
    assert float(short.get("data-from-x")) < rejoin_x
    path = short.find("{*}path").get("d")
    lead = re.match(r"M[-\d.,]+ L([-\d.]+),([-\d.]+)", path)
    assert lead and float(lead[1]) >= rejoin_x
    assert float(lead[2]) == float(short.get("data-from-y"))
    assert short.get("data-to-x") == long.get("data-to-x")
    assert short.get("data-to-y") == long.get("data-to-y")
    exits = branch.findall('.//{*}g[@data-opcode="yield"]')
    assert len(exits) == 2
    for exit_node in exits:
        assert not any(
            (t.text or "").startswith("args:")
            for t in exit_node.findall("{*}g/{*}text")
        )
