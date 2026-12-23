"""Visible diagram labels retain the choices in a quantum program."""

import xml.etree.ElementTree as ET

import pytest

import qamomile as qm
from qamomile.visualization import draw


def _labels(source, entry="sample", **options):
    """Read all character data inside the SVG text elements."""
    program = qm.build_source(source).specialize(entry)
    xml = ET.fromstring(draw(program, **options).to_svg())
    return ["".join(text.itertext()) for text in xml.findall(".//{*}text")]


def test_document_titles_preserve_unicode_and_escape_invalid_xml_characters():
    """A source module's name remains readable in SVG and HTML exports."""
    program = qm.build_source(
        """
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bit]:
    return qm.measure(qm.prepare(0))
""",
        module_name="回\x01路<&>",
    ).specialize("sample")
    diagram = draw(program)
    assert diagram.display.entrypoint == "回\x01路<&>.sample"
    xml = ET.fromstring(diagram.to_svg())
    assert xml.findtext("{*}title") == "回�路<&>.sample"
    assert xml.findtext(".//{*}text") == "回�路<&>.sample"
    html = diagram.to_html()
    assert "<title>回�路&lt;&amp;&gt;.sample — Qamomile</title>" in html
    assert "<strong>Qamomile · 回�路&lt;&amp;&gt;.sample</strong>" in html
    assert "\x01" not in html


def test_five_qubit_measurements_show_one_label_per_wire():
    """A viewer that unwraps unknown tags still shows each measurement once."""
    source = """
import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[5]]:
    return qm.measure(qm.qubits(5))
"""
    program = qm.build_source(source).specialize("sample")
    root = ET.fromstring(draw(program, loops="expanded", wires="qubits").to_svg())
    measurements = root.findall('.//{*}g[@data-gate="measure"]')
    assert len(measurements) == 5
    for index, gate in enumerate(measurements):
        labels = ["".join(text.itertext()) for text in gate.findall(".//{*}text")]
        assert sorted(labels) == [f"m{index}", "measure"]
    assert root.find(".//{*}text//{*}title") is None


@pytest.mark.parametrize("comparison", ["n < 1", "n > 1", "0 <= n != 2"])
def test_branch_shows_ordered_comparison(comparison):
    """The visible predicate distinguishes chained and reversed comparisons."""
    source = f"""
import qamomile as qm
@qm.qkernel
def sample(n: qm.Param[qm.Int]) -> qm.Shot[qm.Bits[1]]:
    q = qm.qubits(1)
    if {comparison}:
        q = qm.x(q)
    return qm.measure(q)
"""
    assert f"if {comparison}" in _labels(source)


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("positions", {"pair[0]", "pair[1]"}),
        ("fields", {"pair.left", "pair.right"}),
        ("slices", {"values[:cut]", "values[cut:]", "values[::cut]"}),
        ("axes", {"X(i)", "Y(i)", "Z(i)"}),
        ("casts", {"Bool(value)", "Int(value)"}),
    ],
)
def test_classical_labels_preserve_operation_attributes(entry, expected):
    """Distinct members, boundaries, axes and conversions remain readable."""
    source = """
from typing import NamedTuple
import qamomile as qm

class Pair(NamedTuple):
    left: qm.Int
    right: qm.Int

@qm.qkernel
def positions(pair: qm.Param[tuple[qm.Int, qm.Int]]) -> qm.Int:
    return pair[0] - pair[1]

@qm.qkernel
def fields(pair: qm.Param[Pair]) -> qm.Int:
    return pair.left - pair.right

@qm.qkernel
def slices(values: qm.Param[qm.Vector[qm.Int, 5]], cut: qm.Const[qm.Int]) -> qm.Int:
    return values[:cut][0] + values[cut:][0] + values[::cut][0]

@qm.qkernel
def axes(i: qm.Const[qm.Int]) -> qm.Const[qm.Observable]:
    return qm.X(i) + qm.Y(i) + qm.Z(i)

@qm.qkernel
def casts(value: qm.Param[qm.Real]) -> tuple[qm.Bool, qm.Int]:
    return bool(value), int(value)
"""
    diagram = draw(qm.build_source(source)[entry], classical="expanded")
    svg = ET.fromstring(diagram.to_svg())
    assert expected <= {text.text for text in svg.findall(".//{*}text")}
    assert expected <= {value.label for value in diagram.values}


def test_long_aggregate_names_leave_room_for_the_selected_member():
    """Truncating the base name preserves the distinction between tuple slots."""
    name = "long_input_" * 30
    program = qm.build_source(f"""
import qamomile as qm
@qm.qkernel
def sample({name}: qm.Param[tuple[qm.Int, qm.Int]]) -> qm.Int:
    return {name}[0] - {name}[1]
""")["sample"]
    projections = [
        node.label for node in draw(program).nodes if node.opcode == "classical.project"
    ]
    assert len(projections) == 2
    assert projections[0].endswith("…[0]")
    assert projections[1].endswith("…[1]")


@pytest.mark.parametrize("mask", [1, 2])
def test_visible_control_mask(mask):
    """The activation state is legible in the ordinary register view."""
    source = f"""
import qamomile as qm
@qm.qkernel
def flip(q: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[1]]:
    return qm.x(q)
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[3]]:
    c, q = qm.split_at(qm.qubits(3), 2)
    c, q = qm.control(flip, c, q, control_state={mask})
    return qm.measure(qm.concat(c, q))
"""
    assert any(
        f"control_state={mask}" in label and "flip" in label
        for label in _labels(source)
    )


@pytest.mark.parametrize("order", ["stay, flip", "flip, stay"])
def test_multiplex_shows_choice_order(order):
    """Switching which operation is selected by zero changes the visible label."""
    source = f"""
import qamomile as qm
@qm.qkernel
def stay(q: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[1]]:
    return q
@qm.qkernel
def flip(q: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[1]]:
    return qm.x(q)
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[2]]:
    idx, q = qm.split_at(qm.prepare((1, 0)), 1)
    idx, q = qm.multiplex(idx, ({order}), q)
    return qm.measure(qm.concat(idx, q))
"""
    assert any(order in label for label in _labels(source))


def test_large_control_mask_preserves_bits_and_target():
    """Both the complete mask and the callee survive compact notation."""
    template = """
import qamomile as qm
@qm.qkernel
def flip(q: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[1]]:
    return qm.x(q)
@qm.qkernel
def keep(q: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[1]]:
    return q
@qm.qkernel
def sample() -> qm.Q[qm.Bits[803]]:
    c, q = qm.split_at(qm.qubits(803), 802)
    c, q = qm.control(TARGET, c, q, control_state=MASK)
    return qm.concat(c, q)
"""
    for mask, target in (
        (1 << 801, "flip"),
        (1 << 801 | 1, "flip"),
        (1 << 801, "keep"),
    ):
        source = template.replace("MASK", str(mask)).replace("TARGET", target)
        label = next(label for label in _labels(source) if "control_state=" in label)
        digits, name = label.removeprefix("control_state=").split(" · ")
        assert (int(digits, 0), name) == (mask, target)


def test_boxed_call_preserves_its_specialization_identity():
    """A boxed higher-order function identifies which specialization is called."""
    template = """
import qamomile as qm
@qm.qkernel
def flip(q: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[1]]:
    return qm.x(q)
@qm.qkernel
def keep(q: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[1]]:
    return q
@qm.qkernel
def apply(unitary: qm.QKernel[qm.Q[qm.Bits[1]], qm.Q[qm.Bits[1]]], q: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[1]]:
    return unitary(q)
@qm.qkernel
def sample() -> qm.Bits[1]:
    return qm.measure(apply(TARGET, qm.qubits(1)))
"""
    captions = []
    for target in ("flip", "keep"):
        labels = _labels(template.replace("TARGET", target), inline_depth=0)
        captions.append(next(label for label in labels if label.startswith("apply ")))
    assert captions[0] != captions[1]


def test_register_inputs_and_crossing_wires_have_distinct_labels():
    """Each crossed input label is anchored on its own destination lane."""
    source = """
import qamomile as qm
@qm.qkernel
def sample(angles: qm.Param[qm.Vector[qm.Real, 3]]) -> qm.Bits[3]:
    q = qm.qubits(3)
    for i in range(3):
        q = qm.ry(q, angles[i], target=2-i)
    return qm.measure(q)
"""
    xml = ET.fromstring(draw(qm.build_source(source).specialize("sample")).to_svg())
    checked_crossing = False
    for parent in xml.iter():
        texts = [
            (text.get("x"), text.get("y"))
            for edge in parent.findall('{*}g[@data-edge="dataflow"]')
            for text in edge.findall(".//{*}text")
            if "".join(text.itertext()).startswith("v")
        ]
        assert len(texts) == len(set(texts))
        if len(texts) > 1:
            checked_crossing = True
    assert checked_crossing


@pytest.mark.parametrize("depth", [0, 1])
@pytest.mark.parametrize("length", [180, 320])
def test_long_call_name_fits_its_box_with_and_without_the_function_body(depth, length):
    """Even an identity function can have a title much wider than its contents."""
    name = "W" * (length - 4) + "_end"
    source = f"""
import qamomile as qm
@qm.qkernel
def {name}(q: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[1]]:
    return q
@qm.qkernel
def sample() -> qm.Bits[1]:
    return qm.measure({name}(qm.qubits(1)))
"""
    diagram = draw(qm.build_source(source).specialize("sample"), inline_depth=depth)
    call = ET.fromstring(diagram.to_svg()).find('.//{*}g[@data-opcode="qcore.call"]')
    assert call is not None
    label_group = call.find("{*}g[{*}text]")
    box = call.find("{*}rect")
    assert label_group is not None and label_group.findtext("{*}title") == name
    title = label_group.find("{*}text")
    assert title is not None and box is not None
    caption = "".join(title.itertext())
    if length == 180:
        assert caption == name
    else:
        prefix, suffix = caption.split("…")
        assert prefix and name.startswith(prefix)
        assert suffix and name.endswith(suffix)
        assert len(caption) < len(name)
    assert float(title.attrib["x"]) + 11 * len(caption) < float(box.attrib["width"])
