"""Check visible geometry and annotations on native qubit lanes."""

import re
from xml.etree import ElementTree as ET

import pytest

import qamomile as qm
from qamomile.visualization import draw
from tests.qamomile.conftest import CONTROLLED_PHASE_SOURCE


def concrete_svg(source, name="sample"):
    """Render a source circuit through the public concrete view."""
    program = qm.build_source(source).specialize(name)
    return ET.fromstring(draw(program, loops="expanded", wires="qubits").to_svg())


def visible_labels(element):
    """Read the visible SVG text independently of hover titles."""
    return ["".join(label.itertext()) for label in element.iterfind(".//{*}text")]


NESTED = """
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bit]:
    a = qm.measure(qm.h(qm.prepare(False)))
    b = qm.measure(qm.h(qm.prepare(False)))
    target = qm.prepare(False)
    if a:
        if b:
            target = qm.x(target)
    else:
        if b:
            target = qm.z(target)
    return qm.measure(target)
"""


def assert_measurement_reaches(root, bit, condition_count):
    """Follow rendered path endpoints from a measurement box to its predicates."""
    connections = {}
    ends = []

    def collect(element, x=0, y=0):
        if transform := element.get("transform"):
            dx, dy = map(float, re.findall(r"[-0-9.]+", transform))
            x, y = x + dx, y + dy
        if element.get("data-gate") == "measure" and bit in visible_labels(element):
            box = element.find("{*}rect")
            starts.append(
                (
                    x + float(box.get("x")) + float(box.get("width")) / 2,
                    y + float(box.get("y")) + float(box.get("height")),
                )
            )
        if bit in (element.get("data-routed-bit"), element.get("data-condition-bit")):
            path = element.find("{*}path").get("d")
            sx, sy, *rest = re.findall(r"[-0-9.]+", path)
            start = (x + float(sx), y + float(sy))
            end = (x + float(rest[-2]), y + float(rest[-1]))
            connections.setdefault(start, []).append(end)
            if marker := element.findall("{*}circle"):
                ends.append(
                    (x + float(marker[0].get("cx")), y + float(marker[0].get("cy")))
                )
        for child in element:
            collect(child, x, y)

    starts = []
    collect(root)
    assert len(starts) == 1 and len(ends) == condition_count
    reached = set(starts)
    pending = list(starts)
    while pending:
        new = set(connections.get(pending.pop(), ())) - reached
        reached.update(new)
        pending.extend(new)
    assert set(ends) <= reached


def test_measurement_reaches_nested_conditions_in_both_alternatives():
    """Each exclusive arm can use a bit measured before the outer branch."""
    root = concrete_svg(NESTED)
    assert visible_labels(root).count("if m1") == 2
    assert_measurement_reaches(root, "m1", 2)


def test_branch_measurements_reach_a_subsequent_condition():
    """Values measured in exclusive alternatives emerge at the next predicate."""
    root = concrete_svg("""
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bit]:
    choice = qm.measure(qm.h(qm.prepare(False)))
    target = qm.prepare(False)
    if choice:
        use_x = qm.measure(qm.h(qm.prepare(False)))
    else:
        use_x = qm.measure(qm.prepare(False))
    if use_x:
        target = qm.x(target)
    return qm.measure(target)
""")
    assert_measurement_reaches(root, "m0", 2)
    assert_measurement_reaches(root, "m1", 1)
    assert_measurement_reaches(root, "m2", 1)


def test_exclusive_arms_bind_to_the_same_physical_qubit():
    """A conditional has one input and output for each participating qubit."""
    outer = concrete_svg(NESTED).find('.//{*}g[@data-gate="if"]')
    frame = outer.find("{*}rect")
    ports = outer.findall('{*}circle[@data-branch-port="q2"]')
    left = float(frame.get("x"))
    assert [float(port.get("cx")) for port in ports] == [
        left,
        left + float(frame.get("width")),
    ]
    assert len({port.get("cy") for port in ports}) == 1
    arms = outer.findall("{*}g[@transform]")
    assert [arm.findtext("{*}g/{*}text") for arm in arms] == ["true", "false"]
    for arm in arms:
        assert [t.text for t in arm.findall("{*}g/{*}text")].count("q2") == 2
    assert "One arm runs" in visible_labels(outer)
    for wire in outer.findall("{*}path"):
        _, y1, _, y2 = map(float, re.findall(r"[-0-9.]+", wire.get("d")))
        assert y1 == y2


@pytest.mark.parametrize(
    ("source_condition", "label"),
    [("a == b", "m0 == m1"), ("a != b", "m0 != m1"), ("a == b != a", "m0 == m1 != m0")],
)
def test_two_bit_comparison_preserves_operator(source_condition, label):
    """Concrete bit predicates preserve each operator in a comparison chain."""
    source = NESTED[: NESTED.index("    if a:")] + (
        f"    if {source_condition}:\n"
        "        target = qm.x(target)\n"
        "    return qm.measure(target)\n"
    )
    predicate = next(
        label
        for label in visible_labels(concrete_svg(source))
        if label.startswith("if ")
    )
    assert label in predicate


def test_angle_labels_keep_vector_indices_visible():
    """Two rotations in successive layers display their distinct array elements."""
    root = concrete_svg("""
import qamomile as qm
@qm.qkernel
def sample(gammas: qm.Param[qm.Vector[qm.Real, 2]]) -> qm.Shot[qm.Bits[1]]:
    q = qm.qubits(1)
    for i in range(2):
        q = qm.rz(q, 2.0 * gammas[i])
    return qm.measure(q)
""")
    angles = [visible_labels(g)[0] for g in root.findall('.//{*}g[@data-gate="rz"]')]
    assert len(angles) == 2
    assert "gammas[0]" in angles[0] and "gammas[1]" in angles[1]


def test_compound_angle_marks_approximation_once_and_preserves_unary_sign():
    """Negating a product preserves its grouping, exact factor and parameter."""
    root = concrete_svg("""
import qamomile as qm
@qm.qkernel
def sample(theta: qm.Param[qm.Real]) -> qm.Shot[qm.Bit]:
    q = qm.ry(qm.prepare(0), -(theta * 1.5707963267948966))
    return qm.measure(q)
""")
    gate = root.find('.//{*}g[@data-gate="ry"]')
    assert visible_labels(gate) == ["≈−(theta * 1.5708)", "ry"]
    assert gate.findtext("{*}g/{*}title") == "−(theta * 1.5707963267948966)"


def test_adjoint_angle_displays_the_signed_literal_and_retains_the_expression():
    """Negating a negative rotation reads as a positive angle on the wire."""
    root = concrete_svg("""
import qamomile as qm
@qm.qkernel
def rotate(q: qm.Q[qm.Bit]) -> qm.Q[qm.Bit]:
    return qm.ry(q, -0.0317824123)
@qm.qkernel
def sample() -> qm.Shot[qm.Bit]:
    return qm.measure(qm.adjoint(rotate, qm.prepare(0)))
""")
    gate = root.find('.//{*}g[@data-gate="ry"]')
    assert visible_labels(gate) == ["≈0.0317824", "ry"]
    assert gate.findtext("{*}g/{*}title") == "−(-0.0317824123)"


@pytest.mark.parametrize(("name", "levels"), [("theta", 8), ("angle_" * 20, 1)])
def test_complete_angle_tooltip_keeps_deep_literals_and_long_names(name, levels):
    """The full hover text preserves every operand beyond the visible limits."""
    expression = "3.141592653589793"
    for _ in range(levels):
        expression = f"({name} + {expression})"
    root = concrete_svg(f"""
import qamomile as qm
@qm.qkernel
def sample({name}: qm.Param[qm.Real]) -> qm.Shot[qm.Bit]:
    return qm.measure(qm.ry(qm.prepare(0), {expression}))
""")
    angle = root.find('.//{*}g[@data-gate="ry"]/{*}g')
    assert "…" in angle.findtext("{*}text")
    assert angle.findtext("{*}title") == expression


def test_angle_tooltip_enforces_svg_budget_while_expanding_shared_subexpressions(
    monkeypatch,
):
    """Repeated uses of a small expression tree cannot allocate unbounded text."""
    from qamomile.circuit import ClassicalExpr, ParameterValue
    from qamomile.visualization import _render

    monkeypatch.setattr(_render, "_MAX_SVG_BYTES", 1024)
    expr = ParameterValue("theta")
    for _ in range(40):
        expr = ClassicalExpr("classical.add", (expr, expr))
    with pytest.raises(qm.CapabilityError, match="Q7401.*output limit"):
        _render._parameter_label(expr)


def test_controlled_phase_displays_its_operation():
    """The phase badge is connected to its control and preserves its exact angle."""
    root = concrete_svg(CONTROLLED_PHASE_SOURCE, "controlled_phase")
    gate = root.find('.//{*}g[@data-gate="global_phase"]')
    assert visible_labels(gate) == ["global_phase(≈3.14159)"]
    assert gate.findtext("{*}g/{*}title") == "global_phase(3.141592653589793)"
    box = gate.find("{*}rect")
    control = gate.find('{*}circle[@data-control="q0"]')
    box_bottom = float(box.get("y")) + float(box.get("height"))
    control_top = float(control.get("cy")) - float(control.get("r"))
    assert any(
        tuple(map(float, re.findall(r"-?[\d.]+", path.get("d"))))
        == (float(control.get("cx")), box_bottom, float(control.get("cx")), control_top)
        for path in gate.findall("{*}path")
    )


@pytest.mark.parametrize(
    ("angle", "visible"),
    [("0.5", "0.5"), ("-5.551115123125783e-17", "≈-5.55112e-17")],
)
def test_gate_parameters_keep_exact_values_including_small_angles(angle, visible):
    """Ordinary and global phases share precision and preserve small rotations."""
    root = concrete_svg(f"""
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[1]]:
    state = qm.qubits(1)
    state = qm.ry(state, {angle}, target=0)
    state = qm.global_phase(state, {angle})
    return qm.measure(state)
""")
    gate = root.find('.//{*}g[@data-gate="ry"]')
    phase = root.find('.//{*}g[@data-gate="global_phase"]')
    assert visible_labels(gate) == [visible, "ry"]
    assert gate.findtext("{*}g/{*}title") == angle
    assert visible_labels(phase) == [f"global_phase({visible})"]
    assert phase.findtext("{*}g/{*}title") == f"global_phase({angle})"
    assert phase.find("{*}circle") is None
    box = phase.find("{*}rect")
    label = phase.find("{*}g/{*}text")
    for axis, dimension in [("x", "width"), ("y", "height")]:
        assert (
            float(box.get(axis))
            < float(label.get(axis))
            < float(box.get(axis)) + float(box.get(dimension))
        )


def test_gate_annotations_follow_their_qubit():
    """An angle or measurement ID stays beside its gate on a lower lane."""
    root = concrete_svg("""
import qamomile as qm
@qm.qkernel
def sample(theta: qm.Param[qm.Real]) -> qm.Shot[qm.Bits[5]]:
    state = qm.ry(qm.qubits(5), theta, target=4)
    return qm.measure(state)
""")
    for gate in root.findall(".//{*}g[@data-gate]"):
        label = gate.find("{*}g/{*}text")
        box = gate.find("{*}rect")
        assert label is not None and box is not None
        assert 0 < float(box.attrib["y"]) - float(label.attrib["y"]) < 12


def test_feedback_bypasses_the_entire_previous_branch():
    """A bit needed later runs outside an intervening branch's alternatives."""
    root = concrete_svg("""
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bit]:
    a = qm.measure(qm.h(qm.prepare(False)))
    b = qm.measure(qm.h(qm.prepare(False)))
    q = qm.prepare(False)
    if a:
        q = qm.x(q)
    if a != b:
        q = qm.z(q)
    return qm.measure(q)
""")
    first, second = [
        g.find("{*}rect") for g in root.findall('.//{*}g[@data-gate="if"]')
    ]
    bottom = float(first.attrib["y"]) + float(first.attrib["height"])
    right = float(first.attrib["x"]) + float(first.attrib["width"])
    second_x = float(second.attrib["x"])
    pins = []
    turns = []
    for bit in ("m0", "m1"):
        edge = root.findall(f'.//{{*}}g[@data-condition-bit="{bit}"]')[-1]
        end = edge.find("{*}circle")
        pins.append(float(end.get("cy")))
        height = max(
            float(m.group(1))
            for wire in root.findall(f'.//{{*}}g[@data-routed-bit="{bit}"]')
            for m in re.finditer(
                r"[ML][-\d.]+,([-\d.]+)", wire.find("{*}path").get("d")
            )
        )
        assert height > bottom
        turn = float(re.match(r"M([-\d.]+)", edge.find("{*}path").get("d")).group(1))
        assert right < turn < second_x
        turns.append(turn)
        assert f"m{bit[1:]}" in visible_labels(
            root.findall('.//{*}g[@data-gate="if"]')[1]
        )
    assert root.find('.//{*}circle[@data-bit-junction="m0"]') is not None
    paths = [
        wire.find("{*}path").get("d")
        for wire in root.findall('.//{*}g[@data-routed-bit="m0"]')
    ]
    assert len(paths) == len(set(paths))
    assert turns[0] < turns[1] and pins[0] < pins[1]


def test_idle_qubits_pass_through_branches_and_empty_arms_remain_visible():
    """Only qubits used by an alternative enter its child diagrams."""
    root = concrete_svg(NESTED)
    outer = root.find('.//{*}g[@data-gate="if"]')
    rect = outer.find("{*}rect")
    left = float(rect.get("x"))
    right = left + float(rect.get("width"))
    straight = [
        tuple(map(float, re.findall(r"[-\d.]+", path.get("d"))))
        for path in outer.findall("{*}path")
    ]
    assert (left, 68.0, right, 68.0) in straight
    assert (left, 108.0, right, 108.0) in straight
    for arm in outer.findall("{*}g[@transform]"):
        labels = visible_labels(arm)
        assert "q2" in labels
        assert "q0" not in labels and "q1" not in labels
        assert "No operations" in labels


def test_empty_concrete_view_explains_a_classical_program():
    """A host value computed without circuit instructions still produces a view."""
    labels = visible_labels(
        concrete_svg("""
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bool]:
    return qm.get_current_shot() == 0
""")
    )
    assert "No circuit instructions" in labels
    assert all("measurement bit" not in label for label in labels)


def test_controlled_rotation_angle_stays_beside_its_target():
    """A control above the target keeps the parameter on the target side."""
    root = concrete_svg("""
import qamomile as qm
@qm.qkernel
def sample(theta: qm.Param[qm.Real]) -> qm.Shot[qm.Bits[3]]:
    state = qm.cp(qm.qubits(3), theta, control=0, target=2)
    return qm.measure(state)
""")
    gate = root.find('.//{*}g[@data-gate="cp"]')
    angle = next(t for t in gate.findall(".//{*}text") if t.text == "theta")
    target = gate.find("{*}rect")
    bottom = float(target.get("y")) + float(target.get("height"))
    assert 0 < float(angle.get("y")) - bottom <= 15


def test_inner_and_outer_controls_straddle_a_phase_target():
    """An intrinsic control counts when reserving a clear side for the angle."""
    root = concrete_svg("""
import qamomile as qm
@qm.qkernel
def phase(q: qm.Q[qm.Bits[2]]) -> qm.Q[qm.Bits[2]]:
    return qm.cp(q, 0.125, control=0, target=1)
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[3]]:
    pair, control = qm.split_at(qm.qubits(3), 2)
    control, pair = qm.control(phase, control, pair)
    return qm.measure(qm.concat(pair, control))
""")
    gate = root.find('.//{*}g[@data-gate="cp"]')
    assert {pin.get("data-control") for pin in gate.findall("{*}circle")} == {
        "q0",
        "q2",
    }
    angle = next(label for label in gate.findall(".//{*}text") if label.text == "0.125")
    assert angle.get("text-anchor") == "start"
    assert float(angle.get("x")) > float(gate.find("{*}circle").get("cx"))
