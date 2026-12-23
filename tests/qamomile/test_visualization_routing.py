"""Register wires remain traceable from producer to consumer across operations."""

import re
from itertools import combinations
from xml.etree import ElementTree as ET

from PIL import ImageFont

import qamomile as qm
from qamomile.visualization import draw


def test_parallel_loop_captures_turn_in_height_order_without_double_crossings():
    """Overlapping upward captures keep their order through the loop boundary."""
    from qamomile.stdlib import qaoa_state

    root = ET.fromstring(draw(qaoa_state, classical="expanded").to_svg())
    checked = 0
    for frame in root.findall('.//{*}g[@data-opcode="qcore.for"]'):
        turns = []
        for edge in frame.findall('{*}g[@data-edge="dataflow"]'):
            start, end = (float(edge.get(f"data-{side}-y")) for side in ("from", "to"))
            if start <= end:
                continue
            path = edge.find("{*}path").get("d")
            column = float(path.split()[1].split(",")[0][1:])
            turns.append((start, end, column))
        for upper, lower in combinations(sorted(turns), 2):
            if upper[1] < lower[1] < upper[0] < lower[0]:
                # A later turn for the upper wire would cross the lower wire
                # on both its way into and its way out of the vertical channel.
                assert upper[2] < lower[2]
                checked += 1
    assert checked >= 2


def test_reordered_siblings_keep_parallel_descending_wires_separate():
    """A permutation elsewhere in a gap must not cross a correctly ordered pair."""
    from qamomile.stdlib import fqaoa_state

    root = ET.fromstring(draw(fqaoa_state, loops="folded").to_svg())
    checked = 0
    for scope in root.iter():
        turns = []
        for edge in scope.findall('{*}g[@data-edge="dataflow"]'):
            points = edge.find("{*}path").get("d").split()
            if len(points) != 6 or not all(
                point.startswith("L") for point in points[1:]
            ):
                continue
            p = [tuple(map(float, point[1:].split(","))) for point in points]
            if p[1][0] < p[2][0] and p[1][1] < p[2][1] < p[4][1]:
                turns.append((p[0][0], p[-1][0], p[2][1], p[4][1], p[3][0]))
        for a, b in combinations(sorted(turns), 2):
            if a[:2] == b[:2] and a[2] < b[2] < a[3] < b[3]:
                assert a[4] > b[4]
                checked += 1
    assert checked


def _assert_dash_visible_between_crossings(root, coordinates):
    """A whole dash stays visible between crossings at every possible phase."""
    clearance = float(
        root.find('.//{*}path[@pointer-events="none"]').get("stroke-width")
    )
    dash = root.find('.//{*}g[@data-quantum="false"]/{*}path[@stroke-dasharray]')
    stroke, gap = map(float, dash.get("stroke-dasharray").split())
    ordered = sorted(coordinates)
    # The clear interval may begin just after the start of a dash.
    required = stroke + gap + stroke
    assert min(b - a for a, b in zip(ordered, ordered[1:])) - clearance >= required


def test_independent_bypasses_have_separate_channels_and_clear_labels():
    """Wide input captions fit even when both wires bypass the allocation."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def layer(q: qm.Q[qm.Bits[3]], left: qm.Vector[qm.Real, 4], right: qm.Vector[qm.Real, 4]) -> qm.Q[qm.Bits[3]]:
    return qm.rz(qm.ry(q, left[0], target=0), right[0], target=2)
@qm.qkernel
def sample(left: qm.Param[qm.Vector[qm.Real, 4]], right: qm.Param[qm.Vector[qm.Real, 4]]) -> qm.Shot[qm.Bits[3]]:
    return qm.measure(layer(qm.qubits(3), left, right))
""").specialize("sample")
    diagram = draw(program, inline_depth=0)
    root = ET.fromstring(diagram.to_svg())
    verticals = []
    lanes = []
    bypass_paths = []
    for value in diagram.values:
        if value.label not in {"left", "right"}:
            continue
        edge = root.find(f'.//{{*}}g[@data-edge="dataflow"][@data-value="{value.id}"]')
        path = edge.find("{*}path").get("d")
        bypass_paths.append(path)
        points = [
            tuple(map(float, p.split(",")))
            for p in re.findall(r"[ML]([\d.]+,[\d.]+)", path)
        ]
        start, depart, lower_left, lower_right, arrive, end = points
        assert start[1] == depart[1] and arrive[1] == end[1]
        assert depart[0] == lower_left[0] and arrive[0] == lower_right[0]
        assert lower_left[1] == lower_right[1] > max(start[1], end[1])
        verticals.extend((depart[0], arrive[0]))
        lanes.append(lower_left[1])
        caption = next(
            t for t in edge.findall(".//{*}text") if t.text == value.type_label
        )
        center = float(caption.get("x"))
        font = ImageFont.load_default(size=int(caption.get("font-size")))
        half_width = font.getlength(value.type_label) / 2
        assert arrive[0] < center - half_width < center + half_width < end[0]
    assert len(set(verticals)) == 4 and len(set(lanes)) == 2
    _assert_dash_visible_between_crossings(root, verticals)
    _assert_dash_visible_between_crossings(root, lanes)
    result = next(value for value in diagram.values if value.label == "measure")
    outgoing = root.find(f'.//{{*}}g[@data-edge="dataflow"][@data-value="{result.id}"]')
    # Neither bypass passes the later, lower measurement operation.
    assert max(lanes) < float(outgoing.get("data-from-y"))
    clearances = {
        path.get("d")
        for path in root.findall(".//{*}path[@pointer-events='none']")
        if float(path.get("stroke-width")) > 1.8
    }
    assert clearances.intersection(bypass_paths)
    bus_edges = [
        e
        for e in root.findall('.//{*}g[@data-edge="dataflow"]')
        if e.find(".//{*}text[.='3']") is not None
    ]
    assert bus_edges
    for edge in bus_edges:
        digit = edge.find(".//{*}text[.='3']")
        assert float(digit.get("y")) < float(edge.get("data-to-y"))


def test_dashed_wire_stays_visible_between_its_pin_and_the_first_crossing():
    """A bypass crossing the lower loop input leaves a full dash after its rim."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def layer(angles: qm.Param[qm.Vector[qm.Real, 2]]) -> qm.Q[qm.Bits[2]]:
    q = qm.qubits(2)
    for i in range(2):
        q = qm.ry(q, angles[i], target=i)
    return q
""").specialize("layer")
    root = ET.fromstring(draw(program).to_svg())
    body = root.find('.//{*}g[@data-opcode="loop.body"]')
    scope = body.find("{*}g[@transform]")
    edges = scope.findall(
        '{*}g[@data-edge="dataflow"][@data-from-x="0.0"][@data-quantum="false"]'
    )
    # The upper input splits; its bypass crosses the other input before
    # that lower wire turns down.
    lower = max(edges, key=lambda e: float(e.get("data-from-y")))
    lower_y = float(lower.get("data-from-y"))
    lower_path = lower.find("{*}path")
    lower_turn = float(re.search(r" L([\d.]+),", lower_path.get("d"))[1])
    bypass = max(
        (edge for edge in edges if edge.get("data-value") != lower.get("data-value")),
        key=lambda e: float(e.get("data-to-x")),
    )
    upper_path = bypass.find("{*}path").get("d")
    (_, upper_y), (x, _), (track_x, track_y), *_ = [
        tuple(map(float, coords.split(",")))
        for coords in re.findall(r"[ML]([\d.]+,[\d.]+)", upper_path)
    ]
    assert upper_y < lower_y < track_y and x == track_x < lower_turn
    mask = scope.find(f'{{*}}path[@d="{upper_path}"][@pointer-events="none"]')
    rim = scope.find(f'{{*}}g[@data-value="{lower.get("data-value")}"]/{{*}}circle')
    pin_edge = float(rim.get("r")) + float(rim.get("stroke-width", "1")) / 2
    dash, space = map(float, lower_path.get("stroke-dasharray").split())
    assert x - float(mask.get("stroke-width")) / 2 - pin_edge >= dash + space + dash


def test_mixed_quantum_and_classical_width_is_not_inferred_from_its_type_label():
    """A concrete measurement product may lack a single native bus width."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[2]]:
    q = qm.qubits(2)
    bit, q = qm.measure_z(q, target=0)
    if bit:
        q = qm.x(q, target=1)
    return qm.measure(q)
""").specialize("sample")
    diagram = draw(program)
    product = next(
        v for v in diagram.values if v.quantum and v.type_label.startswith("tuple[Shot")
    )
    assert product.width is None
    root = ET.fromstring(diagram.to_svg())
    edge = root.find(f'.//{{*}}g[@data-edge="dataflow"][@data-value="{product.id}"]')
    assert edge.find("{*}line") is None
    assert product.type_label in [t.text for t in edge.findall(".//{*}title")]


def test_adjacent_curve_finishes_before_other_values_arrive():
    """The multiplier's output remains distinct from a bypass at the same height."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def combine(a: qm.Param[qm.Real], b: qm.Param[qm.Real], scale: qm.Param[qm.Real]) -> tuple[qm.Real, qm.Real, qm.Real]:
    return (a + b) * scale, a * a, b
""").specialize("combine")
    diagram = draw(program)
    root = ET.fromstring(diagram.to_svg())
    square = next(value for value in diagram.values if value.label == "(a * a)")
    curved = root.find(f'.//{{*}}g[@data-edge="dataflow"][@data-value="{square.id}"]')
    curve = curved.find("{*}path").get("d")
    last_curve_x = float(re.search(r"C[^L]+ ([\d.]+),[\d.]+ L", curve).group(1))
    same_sink = root.findall(
        f'.//{{*}}g[@data-edge="dataflow"][@data-to-x="{curved.get("data-to-x")}"]'
    )
    bypass_turns = []
    for edge in same_sink:
        path = edge.find("{*}path").get("d")
        turns = re.findall(r"L([\d.]+),[\d.]+", path)
        if len(turns) == 5:
            bypass_turns.append(float(turns[-2]))
    assert len(bypass_turns) == 2
    assert last_curve_x < min(bypass_turns)
    # Both inputs to the square use a. These are true branches of one value.
    a = next(value for value in diagram.values if value.label == "a")
    forks = root.findall(f'.//{{*}}circle[@data-junction="true"][@data-value="{a.id}"]')
    starts = root.findall(f'.//{{*}}g[@data-edge="dataflow"][@data-value="{a.id}"]')
    turns = sorted(
        float(re.search(r" L([\d.]+),", item.find("{*}path").get("d")).group(1))
        for item in starts
    )
    assert {float(pin.get("cx")) for pin in forks} == set(turns[:-1])


def test_quantum_register_stays_above_classical_work_on_its_angle():
    """Computing an angle below the quantum bus leaves the upper wire unobstructed."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def phase(state: qm.Q[qm.Bits[1]], time: qm.Param[qm.Real]) -> qm.Q[qm.Bits[1]]:
    return qm.global_phase(state, -0.25 * time)
""").specialize("phase")
    diagram = draw(program)
    state = next(value for value in diagram.values if value.label == "state")
    root = ET.fromstring(diagram.to_svg())
    edge = root.find(f'.//{{*}}g[@data-edge="dataflow"][@data-value="{state.id}"]')
    path = edge.find("{*}path").get("d")
    assert re.fullmatch(r"M[\d.]+,([\d.]+) L[\d.]+,\1", path)


def test_reversed_arguments_cross_at_separate_positions():
    """Five simultaneous values in reverse port order never appear to meet."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def reorder(a: qm.Param[qm.Real], b: qm.Param[qm.Real], c: qm.Param[qm.Real], d: qm.Param[qm.Real], e: qm.Param[qm.Real]) -> tuple[qm.Real, qm.Real, qm.Real, qm.Real, qm.Real]:
    return e, d, c, b, a
""").specialize("reorder")
    root = ET.fromstring(draw(program).to_svg())
    inputs = root.findall('.//{*}g[@data-edge="dataflow"][@data-from-x="0.0"]')
    assert len(inputs) == 5
    verticals = []
    diagonal_ends = []
    horizontal_levels = set()
    for edge in inputs:
        start_y = float(edge.get("data-from-y"))
        end_y = float(edge.get("data-to-y"))
        path = edge.find("{*}path").get("d")
        if start_y == end_y:
            assert path.count(" L") == 1
        else:
            assert "C" not in path
            points = [
                tuple(map(float, coords.split(",")))
                for coords in re.findall(r"[ML]([\d.]+,[\d.]+)", path)
            ]
            turns = [
                (a, b)
                for a, b in zip(points, points[1:])
                if a[0] == b[0] and a[1] != b[1]
            ]
            assert len(turns) == 1
            before, after = turns[0]
            diagonal_ends.append(points[2][0])
            verticals.append(before[0])
            horizontal_levels.add(before[1])
            assert after[1] == end_y
    assert len(set(verticals)) == 4
    _assert_dash_visible_between_crossings(root, verticals)
    mask = root.find('.//{*}path[@pointer-events="none"]')
    dash = inputs[0].find("{*}path").get("stroke-dasharray")
    stroke, gap = map(float, dash.split())
    assert (
        min(verticals) - max(diagonal_ends) - float(mask.get("stroke-width")) / 2
        >= stroke + gap + stroke
    )
    assert horizontal_levels.isdisjoint(float(e.get("data-to-y")) for e in inputs)
    assert not root.findall('.//{*}circle[@data-junction="true"]')


def test_classical_alternatives_share_one_dash_pattern_at_their_result():
    """Unequal branch lengths preserve the gaps where their results merge."""
    program = qm.build_source("""
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bit]:
    index = qm.get_current_shot()
    state = qm.prepare(0)
    if index % 2 == 0:
        state = qm.x(state)
    if index % 2 != 0:
        state = qm.z(state)
    return qm.measure(state)
""").specialize("sample")
    root = ET.fromstring(draw(program).to_svg())
    branch = root.find('.//{*}g[@data-opcode="qcore.if"]')
    returns = branch.findall('{*}g[@data-edge="result-binding"][@data-quantum="false"]')
    assert len(returns) == 2
    assert returns[0].get("data-result-value") == returns[1].get("data-result-value")
    patterns = []
    for edge in returns:
        path = edge.find("{*}path")
        points = [
            tuple(map(float, p.split(",")))
            for p in re.findall(r"[ML]([\d.]+,[\d.]+)", path.get("d"))
        ]
        pin = float(edge.get("data-to-x")), float(edge.get("data-to-y"))
        length = sum(
            abs(ax - bx) + abs(ay - by)
            for (ax, ay), (bx, by) in zip(points, points[1:])
        )
        assert pin in (points[0], points[-1])
        dash, gap = map(float, path.get("stroke-dasharray").split())
        offset = float(path.get("stroke-dashoffset", "0"))
        # Sample one period inward from the common pin on the shared segment.
        distances = [i + 0.5 for i in range(int(dash + gap))]
        if points[-1] == pin:
            distances = [length - d for d in distances]
        patterns.append([(d + offset) % (dash + gap) < dash for d in distances])
    assert patterns[0] == patterns[1]


def test_inline_call_preserves_both_slots_when_the_same_argument_is_passed_twice():
    """The caller, expanded function and its tuple all show both occurrences."""
    module = qm.build_source("""
import qamomile as qm
@qm.qkernel
def pair(a: qm.Real, b: qm.Real) -> tuple[qm.Real, qm.Real]:
    return a, b
@qm.qkernel
def twice(x: qm.Param[qm.Real]) -> tuple[qm.Real, qm.Real]:
    return pair(x, x)
""")
    diagram = draw(module.specialize("twice"))
    call = next(n for n in diagram.nodes if n.kind == "call")
    assert call.inputs == (call.inputs[0],) * 2
    root = ET.fromstring(diagram.to_svg())
    frame = root.find('.//{*}g[@data-opcode="qcore.call"]')
    pins = frame.findall(
        f'{{*}}g[@role="button"][@data-value="{call.inputs[0]}"]/{{*}}circle'
    )
    slots = sorted(float(pin.get("cy")) for pin in pins if float(pin.get("cx")) == 0)
    assert len(slots) == 2
    inbound = frame.findall(
        f'{{*}}g[@data-edge="dataflow"][@data-value="{call.inputs[0]}"]'
    )
    assert sorted(float(edge.get("data-from-y")) for edge in inbound) == slots
    assert len({edge.get("data-to-y") for edge in inbound}) == 2
    inside = frame.find("{*}g[@transform]")
    tuple_inputs = inside.findall(
        f'{{*}}g[@data-edge="dataflow"][@data-value="{call.inputs[0]}"]'
    )
    assert len(tuple_inputs) == 2
    assert sorted(float(edge.get("data-from-y")) for edge in tuple_inputs) == slots
    assert sorted(float(edge.get("data-to-y")) for edge in tuple_inputs) == slots


def test_branch_binds_each_yield_occurrence_to_its_positional_result():
    """One value in each arm can populate two distinct outer result slots."""
    module = qm.build_source("""
import qamomile as qm
@qm.qkernel
def select(flag: qm.Shot[qm.Bool], x: qm.Shot[qm.Int], y: qm.Shot[qm.Int]) -> tuple[qm.Shot[qm.Int], qm.Shot[qm.Int]]:
    a = y
    b = y
    if flag:
        a = x
        b = x
    return a, b
""")
    diagram = draw(module.specialize("select"))
    branch = next(n for n in diagram.nodes if n.kind == "branch")
    root = ET.fromstring(diagram.to_svg())
    frame = root.find('.//{*}g[@data-opcode="qcore.if"]')
    for arm in branch.children:
        source = arm.outputs[0]
        assert source == arm.outputs[1]
        bindings = [
            frame.find(f'{{*}}g[@data-value="{source}"][@data-result-value="{target}"]')
            for target in branch.outputs[:2]
        ]
        assert float(bindings[0].get("data-from-y")) < float(
            bindings[1].get("data-from-y")
        )
        assert float(bindings[0].get("data-to-y")) < float(bindings[1].get("data-to-y"))


def test_loop_bounds_and_repeated_body_arguments_keep_their_own_slots():
    """A for consumes its bound while every actual capture enters the body."""
    module = qm.build_source("""
import qamomile as qm
@qm.qkernel
def accumulate(n: qm.Const[qm.Int], x: qm.Param[qm.Int]) -> qm.Int:
    total = x
    for i in range(n):
        total = total + n
    return total
""")
    diagram = draw(module["accumulate"])
    loop = next(node for node in diagram.nodes if node.kind == "loop")
    bound = loop.inputs[1]
    assert loop.inputs[3:] == (bound, loop.inputs[4], loop.inputs[4])
    frame = ET.fromstring(diagram.to_svg()).find('.//{*}g[@data-opcode="qcore.for"]')
    for identifier, expected_count in [(bound, 1), (loop.inputs[4], 2)]:
        pins = frame.findall(
            f'{{*}}g[@role="button"][@data-value="{identifier}"]/{{*}}circle'
        )
        outer = sorted(float(p.get("cy")) for p in pins if float(p.get("cx")) == 0)
        assert len(outer) == 2
        edges = frame.findall(
            f'{{*}}g[@data-edge="dataflow"][@data-value="{identifier}"]'
        )
        assert (
            sorted(float(e.get("data-from-y")) for e in edges)
            == outer[-expected_count:]
        )
        assert len({e.get("data-to-y") for e in edges}) == expected_count
