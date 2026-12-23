"""Pure presentation of native display ports and concrete circuit instructions."""

from __future__ import annotations

import heapq
import html
import json
import math
import re
import uuid
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

from qamomile.circuit import (
    CircuitBlock,
    CircuitInstruction,
    CircuitProgram,
    CircuitValue,
    ClassicalExpr,
    MeasurementBit,
    ParameterValue,
    ScalarParameter,
)
from qamomile.errors import CapabilityError

from ._model import Display, DisplayNode, DisplayValue

_MAX_SVG_BYTES = 4_000_000
_MAX_HTML_BYTES = 16_000_000
_QUANTUM = "#246b83"
_CLASSICAL = "#92601f"
_BORDER = "#ccd9de"
_CLASSICAL_DASH = (4, 3)
_CLASSICAL_DASH_STYLE = ' stroke-dasharray="{} {}"'.format(*_CLASSICAL_DASH)
_CROSSING_WIDTH = 10
# If a crossing gap ends partway through a dash, the next whole dash can
# start up to one period later. Leave room for that dash before another
# crossing or a pin (including its rim, narrower than a crossing gap).
_FULL_DASH_SPAN = sum(_CLASSICAL_DASH) + _CLASSICAL_DASH[0]
_WIRE_PITCH = _CROSSING_WIDTH + _FULL_DASH_SPAN
_BEND_CLEARANCE = _CROSSING_WIDTH // 2 + _FULL_DASH_SPAN
_TURN_OFFSET_Y = 22
_TIME_AXIS_WIDTH = 52
_SPECIALIZATION_DIGEST = re.compile(r"\[#([0-9a-f]{12})[0-9a-f]{52}\]")
_QUALIFIED_TYPE = re.compile(r"(?<![\w.])(?:[^\W\d]\w*\.)+([^\W\d]\w*)")


class _SvgParts(list[str]):
    """Bound allocated SVG fragments before joining the complete document.

    Attributes:
        size (int): Encoded bytes retained by this builder.
    """

    def __init__(self) -> None:
        """Create an empty fragment builder."""
        super().__init__()
        self.size = 0

    def append(self, part: str) -> None:
        """Append a fragment within the output allocation limit.

        Args:
            part (str): One generated SVG fragment.

        Raises:
            CapabilityError: If the SVG output budget would be exceeded.
        """
        self.size += len(part.encode())
        if self.size > _MAX_SVG_BYTES:
            raise CapabilityError("Q7401: rendered SVG exceeds its output limit")
        super().append(part)


def _abbreviate(label: str, limit: int) -> str:
    """Keep both ends of a bounded label, including final parameter indices.

    Args:
        label (str): Text to show.
        limit (int): Positive maximum number of visible characters.

    Returns:
        str: Original text or a middle-ellipsized label.
    """
    if len(label) <= limit:
        return label
    split = limit // 2
    suffix_length = limit - split - 1
    return label[:split] + "…" + label[len(label) - suffix_length :]


def _xml_safe_label(label: str) -> str:
    """Replace characters that XML 1.0 cannot represent in a diagram label.

    Args:
        label (str): Full label from the display model.

    Returns:
        str: Label with invalid characters replaced, ready for escaping.
    """
    return "".join(
        character
        if character in "\t\n\r"
        or 0x20 <= ord(character) <= 0xD7FF
        or 0xE000 <= ord(character) <= 0xFFFD
        or 0x10000 <= ord(character) <= 0x10FFFF
        else "�"
        for character in label
    )


def _compact_real(value: float, exact: str) -> tuple[str, bool]:
    """Format a real literal and report whether the caption rounds its value.

    Args:
        value (float): Native binary floating-point value.
        exact (str): Its round-trippable text from the display projection.

    Returns:
        tuple[str, bool]: Visible numeric text and whether it is an approximation.
    """
    if len(exact) <= 9:
        return exact, False
    short = format(value, ".6g")
    return short, float(short) != value


def _literal_caption(value: DisplayValue) -> str:
    """Format an inline constant without interpreting a source identifier.

    Args:
        value (DisplayValue): Output of a native constant operation.

    Returns:
        str: A bounded caption with a precision marker for rounded real values.
    """
    if value.type_label == "Real":
        try:
            number = float(value.label)
        except ValueError:
            pass  # This value carries a source name instead of a numeric caption.
        else:
            text, rounded = _compact_real(number, value.label)
            return "≈" + text if rounded else text
    return _abbreviate(value.label, 24)


def _text(
    x: float,
    y: float,
    label: str,
    *,
    limit: int = 55,
    size: int = 12,
    anchor: str = "start",
    compact_call: bool = False,
    tooltip: str | None = None,
) -> str:
    """Place bounded text with an accessible, escaped full label.

    Keep the title outside the text element so viewers that strip title tags
    cannot paint the tooltip as part of the label.

    Args:
        x (float): Horizontal position.
        y (float): Baseline position.
        label (str): Full native-derived label.
        limit (int): Maximum visible characters; defaults to 55.
        size (int): Font size in SVG units; defaults to 12.
        anchor (str): Text alignment; defaults to start.
        compact_call (bool): Abbreviate compiler-generated call identifiers
            visually while preserving the complete identifier in the tooltip.
        tooltip (str | None): Exact label for a formatted value; defaults to label.

    Returns:
        str: SVG group with the full tooltip and the visible text as siblings.
    """
    label = _xml_safe_label(label)
    visible = _SPECIALIZATION_DIGEST.sub(r"[#\1…]", label) if compact_call else label
    visible = _abbreviate(visible, limit)
    return (
        f"<g><title>{html.escape(label if tooltip is None else _xml_safe_label(tooltip))}</title>"
        f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">'
        f"{html.escape(visible)}</text></g>"
    )


def _rect(
    x: float, y: float, width: float, height: float, fill: str = "#ffffff"
) -> str:
    """Draw one operation or structured control boundary.

    Args:
        x (float): Left coordinate.
        y (float): Top coordinate.
        width (float): Horizontal extent.
        height (float): Vertical extent.
        fill (str): Surface color; defaults to white.

    Returns:
        str: SVG rectangle.
    """
    return f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="6" fill="{fill}" stroke="{_BORDER}"/>'


def _line(x1: float, y1: float, x2: float, y2: float, quantum: bool = True) -> str:
    """Draw a quantum edge or explicitly dashed classical dependency.

    Args:
        x1 (float): Start horizontal coordinate.
        y1 (float): Start vertical coordinate.
        x2 (float): End horizontal coordinate.
        y2 (float): End vertical coordinate.
        quantum (bool): Use solid quantum styling when true.

    Returns:
        str: SVG dataflow edge.
    """
    dash = "" if quantum else _CLASSICAL_DASH_STYLE
    return f'<path d="M{x1},{y1} L{x2},{y2}" fill="none" stroke="{_QUANTUM if quantum else _CLASSICAL}" stroke-width="1.5"{dash}/>'


@dataclass
class _Scene:
    """Measured local geometry for a horizontal operation or sequence.

    Attributes:
        width (float): Horizontal extent in SVG units.
        height (float): Vertical extent in SVG units.
        content (str): Escaped SVG fragments in local coordinates.
        inputs (tuple[tuple[int, float, float], ...]): Incoming pins in visual order.
        outputs (tuple[tuple[int, float, float], ...]): Outgoing pins in visual order.
    """

    width: float
    height: float
    content: str
    inputs: tuple[tuple[int, float, float], ...] = ()
    outputs: tuple[tuple[int, float, float], ...] = ()


_T = TypeVar("_T")
_Pin = tuple[int, float, float]
_Point = tuple[float, float]


def _pin_positions(pins: Sequence[_Pin]) -> dict[int, list[_Point]]:
    """Group all coordinates of each value in native occurrence order.

    Args:
        pins (Sequence[_Pin]): Pins in stable quantum-first display order.

    Returns:
        dict[int, list[_Point]]: Every physical position for each value.
    """
    positions: dict[int, list[_Point]] = {}
    for identifier, x, y in pins:
        positions.setdefault(identifier, []).append((x, y))
    return positions


def _match_ports(
    values: Sequence[int], positions: dict[int, list[_T]]
) -> Iterator[_T | None]:
    """Match repeated operand or result slots to the available occurrences.

    Matching from the end keeps a while carry attached to the state slot when
    its preceding predicate has the same value. A single producer can feed
    arbitrarily many operands.

    Args:
        values (Sequence[int]): Required value IDs in native slot order.
        positions (dict[int, list[_T]]): Available locations for each value.

    Yields:
        _T | None: Matching location, or None for a hidden value.
    """
    remaining = Counter(values)
    for identifier in values:
        available = positions.get(identifier)
        yield (
            available[max(0, len(available) - remaining[identifier])]
            if available
            else None
        )
        remaining[identifier] -= 1


def _place(scene: _Scene, x: float, y: float) -> str:
    """Translate measured local geometry without changing its dataflow facts.

    Args:
        scene (_Scene): Local geometry.
        x (float): Horizontal offset in SVG units.
        y (float): Vertical offset in SVG units.

    Returns:
        str: Translated SVG group.
    """
    return f'<g transform="translate({x},{y})">{scene.content}</g>'


def _bus_width_label(value: DisplayValue) -> str:
    """Return the width printed beside a register bus mark.

    Args:
        value (DisplayValue): Native typed wire.

    Returns:
        str: The concrete bus width when a width annotation applies.
    """
    if value.quantum and value.width is not None and value.width != 1:
        return str(value.width)
    return ""


def _wire_text_width(label: str) -> int:
    """Estimate a 10-unit wire caption's width using its narrow and full-width glyphs.

    Args:
        label (str): Visible caption.

    Returns:
        int: Reserved width in SVG units.
    """
    return sum(6 if char in " ilI.,:;|![]()'" else 10 for char in label)


def _wire_type_caption(label: str, name_width: int = 0) -> str:
    """Shorten complete type arguments without moving one inside another.

    Args:
        label (str): Full native type of an annotated wire.
        name_width (int): Space already reserved for its value name, in SVG units.

    Returns:
        str: Bounded caption shared by wire measurement and rendering.
    """
    budget = max(200, name_width)
    if len(label) <= 23:
        # Preserve the full type when it fits the original short caption.
        budget = max(budget, _wire_text_width(label))
    if _wire_text_width(label) > budget and _QUALIFIED_TYPE.search(label):
        label = _QUALIFIED_TYPE.sub(r"…\1", label)
        budget = max(550, budget)  # Allow room for a declared record name.
    name, bracket, _ = label.partition("[")
    suffix = "[…]" if bracket else ""
    keep = min(len(name), (budget - _wire_text_width(suffix)) // 6)
    fallback = _abbreviate(name, keep) + suffix
    while _wire_text_width(fallback) > budget:
        keep -= 1
        fallback = _abbreviate(name, keep) + suffix
    if not bracket:
        return fallback
    # Keep the original end members in reserve if all members cannot fit.
    ends: str | None = None
    while True:
        opens: list[int] = []
        commas: list[int] = []
        deepest = 0
        candidates: list[tuple[int, int, int]] = []
        for index, char in enumerate(label):
            if char == "[":
                opens.append(index)
            elif char == "," and len(opens) == 1:
                commas.append(index)
            elif char == "]":
                if not opens:
                    return fallback
                left = opens.pop()
                saving = _wire_text_width(label[left + 1 : index]) - _wire_text_width(
                    "…"
                )
                if opens and saving > 0 and len(opens) >= deepest:
                    if len(opens) > deepest:
                        deepest = len(opens)
                        candidates.clear()
                    candidates.append((saving, left, index))
        if opens:
            return fallback  # Older compiler descriptions can end mid-argument.
        needed = _wire_text_width(label) - budget
        if needed <= 0:
            return label
        if ends is None:
            ends = ""
            if len(commas) >= 2:
                first = label[len(name) + 1 : commas[0]]
                last = label[commas[-1] + 1 : -1].strip()
                prefix = "" if first == "…" else first + ", "
                suffix = "" if last == "…" else ", " + last
                ends = f"{name}[{prefix}…{suffix}]"
        if candidates:
            # Use the smallest sufficient omission at this depth, or the largest
            # available saving. Prefer keeping the first sibling when tied.
            sufficient = [item for item in candidates if item[0] >= needed]
            _, left, right = (
                min(sufficient, key=lambda item: (item[0], -item[1]))
                if sufficient
                else max(candidates)
            )
            label = label[: left + 1] + "…" + label[right:]
        elif ends:
            # Retry once with the middle members omitted and intact end members.
            label, ends = ends, ""
        else:
            return fallback


def _wire_label_spans(value: DisplayValue) -> tuple[int, int, str]:
    """Measure the text columns above and below the final horizontal wire run.

    Args:
        value (DisplayValue): Native typed wire.

    Returns:
        tuple[int, int, str]: Name/type width, bus-mark width, and displayed type.
    """
    name_width = _wire_text_width(_abbreviate(f"v{value.id} · {value.label}", 22))
    caption = _wire_type_caption(value.type_label, name_width)
    text_span = 16 + max(name_width, _wire_text_width(caption))
    bus = _bus_width_label(value)
    bus_span = 14 + 9 * min(9, len(bus)) if bus else 0
    return text_span, bus_span, caption


@dataclass
class _RegisterWire:
    """A scope-local dependency joining source-ordered node columns.

    Attributes:
        value (int): Native source value ID.
        producer (int): Source scene index, or -1 at the scope input.
        consumer (int): Destination scene index, or the scene count at scope exit.
        start_y (float): Producer pin height in scope coordinates.
        end_y (float): Consumer pin height in scope coordinates.
        departure (int): Bypass departure column within the producer's right gutter.
        arrival (int): Bypass arrival column within the consumer's left gutter.
        lane (int): Bypass lane index, or -1 for adjacent columns.
        turn (int): Independent turn column for reordered pins, or -1 for a curve.
    """

    value: int
    producer: int
    consumer: int
    start_y: float
    end_y: float
    departure: int = 0
    arrival: int = 0
    lane: int = -1
    turn: int = -1


def _overlapping_turns(spans: list[tuple[float, float, _T]]) -> Iterator[list[_T]]:
    """Group turns that can cross between their horizontal runs.

    Args:
        spans (list): Top and bottom heights and identifier of each vertical turn.

    Yields:
        list: Connected groups of turns whose vertical spans meet.
    """
    bundle: list[_T] = []
    bottom = -math.inf
    for top, end_y, turn in sorted(spans, key=lambda span: span[0]):
        if bundle and top > bottom:
            yield bundle
            bundle = []
        bundle.append(turn)
        bottom = max(bottom, end_y)
    if bundle:
        yield bundle


def _separate_reordered_pins(wires: list[_RegisterWire]) -> int:
    """Assign distinct turn columns where smooth connections would bundle.

    Args:
        wires (list[_RegisterWire]): Connections between two adjacent columns.

    Returns:
        int: Width needed for distinct turns, or zero for smooth connections.
    """
    # Contiguous runs in both pin orders can be routed independently. A simple
    # exchange in opposite directions makes a clean X. More complex reordering
    # can produce a multi-way or grazing crossing with a shared curve midpoint.
    ordered = sorted(wires, key=lambda w: (w.start_y, w.end_y))
    farthest = -1
    first = 0
    for index, (rank, _) in enumerate(
        sorted(enumerate(ordered), key=lambda item: item[1].end_y)
    ):
        farthest = max(farthest, rank)
        if farthest != index:
            continue
        if index - first >= 2 or (
            index - first == 1
            and (ordered[first].end_y - ordered[first].start_y)
            * (ordered[index].end_y - ordered[index].start_y)
            > 0
        ):
            turning = [w for w in ordered if w.start_y != w.end_y]
            for column, w in enumerate(turning):
                w.turn = column
            # For descending wires the lowest destination must turn first.
            # Reversed endpoints still cross once, while parallel siblings
            # no longer cross on both sides of the vertical segment.
            descending = [
                (w.start_y + _TURN_OFFSET_Y, w.end_y, w)
                for w in turning
                if w.start_y + _TURN_OFFSET_Y < w.end_y
            ]
            for bundle in _overlapping_turns(descending):
                columns = sorted(w.turn for w in bundle)
                bundle.sort(key=lambda w: w.end_y, reverse=True)
                for w, column in zip(bundle, columns):
                    w.turn = column
            return 16 + _BEND_CLEARANCE + _WIRE_PITCH * (len(turning) - 1) + 16
        first = index + 1
    return 0


def _wire_path(
    start: tuple[float, float], end: tuple[float, float], lead: float, landing: float
) -> str:
    """Connect two pins with horizontal ends and a smooth change of lane.

    Args:
        start (tuple[float, float]): Producer position in SVG units.
        end (tuple[float, float]): Consumer position in SVG units.
        lead (float): End of the horizontal lead out of the producer.
        landing (float): Start of the clear horizontal run at the consumer.

    Returns:
        str: SVG path data in scope coordinates.
    """
    x1, y1 = start
    x2, y2 = end
    path = f"M{x1},{y1}"
    if y1 != y2:
        middle = (lead + landing) / 2
        path += f" L{lead},{y1} C{middle},{y1} {middle},{y2} {landing},{y2}"
    return path + f" L{x2},{y2}"


@dataclass
class _Layout:
    """Lay out native value dependencies with one left-to-right time axis.

    Attributes:
        display (Display): Immutable native facts.
        classical (str): Requested classical presentation.
        literals (set[int]): Native constant outputs shown as inline arguments.
        work (int): Presentation routing work consumed within the bounded request.
        has_loop_result_link (bool): Whether a dotted loop result link was drawn.
    """

    display: Display
    classical: str
    literals: set[int] = field(default_factory=set)
    work: int = 0
    has_loop_result_link: bool = False

    def collect_literals(self, nodes: tuple[DisplayNode, ...]) -> None:
        """Identify constant annotations using native operation categories.

        Args:
            nodes (tuple[DisplayNode, ...]): Native nodes in the current subtree.
        """
        for node in nodes:
            if node.opcode == "qcore.constant":
                self.literals.update(node.outputs)
            self.collect_literals(node.children)

    def ports(
        self, ids: tuple[int, ...], *, keep_literals: bool = False
    ) -> tuple[int, ...]:
        """Order quantum buses above classical dependencies for presentation.

        Args:
            ids (tuple[int, ...]): Native ordered interface IDs.
            keep_literals (bool): Preserve literal exit bindings; defaults to false.

        Returns:
            tuple[int, ...]: Stable quantum-first order, excluding inline literals.
        """
        return tuple(
            sorted(
                (
                    i
                    for i in ids
                    if keep_literals
                    or self.classical == "expanded"
                    or i not in self.literals
                ),
                key=lambda i: not self.display.values[i].quantum,
            )
        )

    def pin(self, identifier: int, x: float, y: float) -> str:
        """Draw an accessible value pin carrying the exact native type and stage.

        Args:
            identifier (int): Display value ID.
            x (float): Horizontal position.
            y (float): Vertical position.

        Returns:
            str: Selectable SVG pin with a full typed tooltip.
        """
        value = self.display.values[identifier]
        color = _QUANTUM if value.quantum else _CLASSICAL
        safe_title = html.escape(
            _xml_safe_label(f"v{identifier} · {value.label} · {value.type_label}")
        )
        return (
            f'<g data-value="{identifier}" data-stage="{value.stage}" '
            f'data-quantum="{str(value.quantum).lower()}" tabindex="0" role="button" '
            f'aria-label="{safe_title}"><title>{safe_title}</title>'
            f'<circle cx="{x}" cy="{y}" r="4" fill="#fff" stroke="{color}"/></g>'
        )

    def edge(
        self,
        identifier: int,
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        path: str | None = None,
        annotation: bool = True,
        interface: bool = False,
        result: int | None = None,
    ) -> str:
        """Connect resolved pins with a monotone horizontal dataflow path.

        Args:
            identifier (int): Native source value ID.
            start (tuple[float, float]): Producer position.
            end (tuple[float, float]): Consumer position.
            path (str | None): Scope-planned path including its clear label run.
            annotation (bool): Include a bounded typed label; defaults to true.
            interface (bool): Mark a region result binding, rather than SSA identity.
            result (int | None): Bound outer value ID for an interface edge.

        Returns:
            str: Selectable solid bus or dashed classical dependency.
        """
        value = self.display.values[identifier]
        x1, y1 = start
        x2, y2 = end
        name_span, bus_span, caption = (
            _wire_label_spans(value) if annotation else (0, 0, "")
        )
        if path is None:
            path = _wire_path(start, end, x1, x2)
        result_attribute = (
            f' data-result-value="{result}"' if result is not None else ""
        )
        dash = "" if value.quantum else _CLASSICAL_DASH_STYLE
        color = _QUANTUM if value.quantum else _CLASSICAL
        parts = (
            f'<g data-value="{identifier}" data-stage="{value.stage}" '
            f'data-quantum="{str(value.quantum).lower()}" data-edge="'
            f'{"result-binding" if interface else "dataflow"}" '
            f'data-from-x="{x1}" data-from-y="{y1}" data-to-x="{x2}" data-to-y="{y2}"{result_attribute}>'
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.8"{dash}/>'
        )
        if annotation:
            label_x = x2 - bus_span - name_span / 2
            parts += _text(
                label_x,
                y2 - 8,
                f"v{identifier} · {value.label}",
                limit=22,
                size=10,
                anchor="middle",
            )
            parts += _text(
                label_x,
                y2 + 15,
                caption,
                limit=len(caption),
                size=10,
                anchor="middle",
                tooltip=value.type_label,
            )
        if bus_span:
            mark = x2 - bus_span + 2
            parts += _line(mark - 3, y2 + 4, mark + 3, y2 - 4)
            parts += _text(
                mark + 5,
                y2 - 5,
                _bus_width_label(value),
                limit=9,
                size=9,
            )
        return parts + "</g>"

    def interface_wires(
        self,
        connections: list[tuple[int, int, tuple[float, float], tuple[float, float]]],
        tracks: dict[_Point, float],
        background: str,
        *,
        outputs: bool = False,
    ) -> str:
        """Route each boundary pin on a separate vertical track.

        Args:
            connections (list): Inner and outer value IDs followed by endpoints.
            tracks (dict[_Point, float]): Horizontal coordinate per outer pin.
            background (str): Surface visible in the gaps at independent crossings.
            outputs (bool): Bind alternative results to their outer value.

        Returns:
            str: Grouped connector strokes with their native value identities.
        """
        grouped: dict[tuple[int, _Point], list[tuple[int, _Point, _Point]]] = {}
        for source, outer, start, end in connections:
            pin = end if outputs else start
            grouped.setdefault((outer, pin), []).append((source, start, end))
        # The usual track order assumes the child pins sit below their outer
        # pins. If a bundle instead rises into a child or descends out of it,
        # the opposite order keeps adjacent wires from crossing each other
        # twice. Keep multi-arm forks on their one shared track and reorder
        # only groups whose vertical spans meet.
        spans = []
        for (_, pin), links in grouped.items():
            inner = [start[1] if outputs else end[1] for _, start, end in links]
            if min(inner) < pin[1] and max(inner) <= pin[1]:
                spans.append((min(inner), pin[1], pin))
        for pins in _overlapping_turns(spans):
            columns = sorted(tracks[pin] for pin in pins)
            pins.sort(key=lambda pin: pin[1], reverse=outputs)
            tracks.update(zip(pins, columns))
        parts = _SvgParts()
        for (outer, pin), links in grouped.items():
            strokes = _SvgParts()
            track = tracks[pin]
            # Anchor dashes at the shared boundary pin; unequal branch lengths
            # would otherwise fill each other's gaps on the common return run.
            shared_return = (
                outputs and len(links) > 1 and not self.display.values[outer].quantum
            )
            for source, start, end in links:
                (x1, y1), (x2, y2) = (end, start) if shared_return else (start, end)
                path = f"M{x1},{y1} L{track},{y1} L{track},{y2} L{x2},{y2}"
                if parts:
                    parts.append(
                        f'<path d="{path}" fill="none" stroke="{background}" stroke-width="{_CROSSING_WIDTH}" pointer-events="none"/>'
                    )
                strokes.append(
                    self.edge(
                        source,
                        start,
                        end,
                        path=path,
                        annotation=False,
                        interface=outputs,
                        result=outer if outputs else None,
                    )
                )
            if len(links) > 1:
                # Intermediate horizontal runs meet the shared vertical stroke
                # at a real fork or join. Crossings between other values stay open.
                heights = sorted(
                    {y for _, start, end in links for _, y in (start, end)}
                )
                color = _QUANTUM if self.display.values[outer].quantum else _CLASSICAL
                for y in heights[1:-1]:
                    strokes.append(
                        f'<circle data-value="{outer}" data-junction="true" cx="{track}" cy="{y}" r="2.8" fill="{color}"/>'
                    )
            parts.append("".join(strokes))
        return "".join(parts)

    def node(self, node: DisplayNode, wanted: set[int] | None = None) -> _Scene:
        """Measure an operation and place its interiors on the same time axis.

        Args:
            node (DisplayNode): Resolved native operation or region.
            wanted (set[int] | None): Used outgoing values; None keeps all outputs.

        Returns:
            _Scene: Typed interfaces and nested horizontal geometry.

        Raises:
            CapabilityError: If a routing, canvas, or output bound is exceeded.
        """
        outputs = self.ports(
            tuple(i for i in node.outputs if wanted is None or i in wanted)
        )
        native_inputs = node.inputs
        if node.kind == "exit" and node.opcode == "yield" and wanted is not None:
            native_inputs = tuple(i for i in native_inputs if i in wanted)
        inputs = self.ports(native_inputs, keep_literals=node.kind == "exit")
        if node.kind == "exit":
            outputs = inputs  # Exit bindings, not newly produced SSA values.
        title = node.opcode.split(".")[-1]
        subtitle = node.kind.upper()
        if node.kind in {"loop", "branch", "region", "iteration", "call"} or (
            node.kind == "classical" and self.classical == "expressions"
        ):
            title = node.label
        if node.kind == "branch":
            subtitle = "Exclusive alternatives"
        elif node.opcode == "while.exit_state":
            subtitle = "after 0+ iterations"
        elif node.opcode == "external":
            title, subtitle = "External declaration", "Signature only"
        title_limit = 256 if node.kind == "call" else 90
        caption = (
            _SPECIALIZATION_DIGEST.sub(r"[#\1…]", title)
            if node.kind == "call"
            else title
        )
        width = max(132.0, 28.0 + 12 * min(len(caption), title_limit))
        fill = (
            "#eef5f7"
            if node.kind in {"loop", "branch", "call"}
            else "#fff8ee"
            if node.kind == "classical"
            else "#ffffff"
        )
        parts = _SvgParts()
        children: _Scene | None = None
        result_ids: tuple[int, ...] = ()
        input_groups: list[Sequence[_Pin]] = []
        result_groups: list[tuple[Sequence[_Pin], list[tuple[int, int]]]] = []
        symbolic_body = next(
            (child for child in node.children if child.opcode == "loop.body"), None
        )
        footers: list[tuple[str, str]] = []
        if not node.children:
            visible_inputs = set(inputs)
            literals = [
                self.display.values[i]
                for i in native_inputs
                if i in self.literals and i not in visible_inputs
            ]
            if literals:
                captions = [_literal_caption(value) for value in literals[:6]]
                if len(literals) > len(captions):
                    captions.append(f"… (+{len(literals) - len(captions)})")
                footers.append(
                    (
                        "args: " + ", ".join(captions),
                        "args: " + ", ".join(value.label for value in literals),
                    )
                )
        if node.kind == "classical" and self.classical == "expanded":
            footers.append((_abbreviate(node.label, 20), node.label))
        if (
            node.kind in {"structure", "classical"}
            and node.outputs
            and wanted is not None
            and wanted.isdisjoint(node.outputs)
        ):
            label = "Result unused" if len(node.outputs) == 1 else "Results unused"
            footers.append(
                (label, "No displayed operation or return uses this output.")
            )
        if node.kind == "loop":
            note = (
                "Body folded"
                if not node.children
                else "One symbolic body; loop results include zero iterations and exits."
                if symbolic_body is not None
                else "Iterations carry yields from left to right; else follows normal completion."
            )
            footers.append((note, note))
        for label, _ in footers:
            width = max(width, 28.0 + 10 * len(label))
        if node.children:
            if node.kind == "branch":
                alternatives = []
                bindings = []
                for native_child in node.children:
                    pairs = list(zip(native_child.outputs, node.outputs))
                    child = self.node(
                        native_child,
                        {source for source, target in pairs if target in outputs},
                    )
                    alternatives.append(child)
                    bindings.append(pairs)
                inner_width = max(child.width for child in alternatives)
                inner_height = sum(child.height + 28 for child in alternatives)
                inner_parts = _SvgParts()
                in_pins = []
                yy = 0.0
                for child, pairs in zip(alternatives, bindings):
                    inner_parts.append(_place(child, 0, yy))
                    arm_inputs = [(i, x, y + yy) for i, x, y in child.inputs]
                    in_pins.extend(arm_inputs)
                    input_groups.append(arm_inputs)
                    result_groups.append(
                        ([(i, x, y + yy) for i, x, y in child.outputs], pairs)
                    )
                    yy += child.height + 28
                children = _Scene(
                    inner_width, inner_height, "".join(inner_parts), tuple(in_pins)
                )
            else:
                if node.kind in {"region", "iteration"}:
                    result_ids = node.outputs
                elif node.kind == "call":
                    result_ids = node.children[-1].inputs
                elif node.kind == "loop" and symbolic_body is None:
                    result_ids = node.children[-1].outputs
                desired = tuple(
                    source
                    for source, target in zip(result_ids, node.outputs)
                    if target in outputs
                )
                # Each while check consumes its predicate, even when the
                # value is neither a loop result nor a data input to the body.
                retained = [
                    child.outputs[0]
                    for child in node.children
                    if child.opcode == "while.condition"
                ]
                if symbolic_body is not None:
                    final = node.children[-1]
                    if node.opcode == "qcore.while":
                        retained.extend(symbolic_body.outputs)
                    else:
                        retained.extend(
                            source
                            for source, target in zip(
                                symbolic_body.outputs, node.outputs
                            )
                            if target in outputs
                        )
                    desired = tuple(
                        source
                        for source, target in zip(final.outputs, node.outputs)
                        if target in outputs
                    )
                scope_inputs = node.inputs
                if node.opcode == "qcore.for":
                    # Range operands are consumed by the loop itself. A value
                    # also captured by the body enters through its capture slot.
                    captures = node.inputs[3:]
                    captured = set(captures)
                    scope_inputs = (
                        tuple(i for i in node.inputs[:3] if i not in captured)
                        + captures
                    )
                children = self.scope(
                    node.children,
                    scope_inputs,
                    desired,
                    retained=tuple(retained),
                    background=fill,
                )
                input_groups.append(children.inputs)
                if symbolic_body is not None:
                    result_ids = node.children[-1].outputs
                result_groups.append(
                    (
                        children.outputs,
                        [
                            (source, target)
                            for source, target in zip(result_ids, node.outputs)
                            if target in outputs
                        ],
                    )
                )
            used = {i for i, _, _ in children.inputs}
            control_count = (
                3 if node.kind == "loop" else 1 if node.kind == "branch" else 0
            )
            inputs = self.ports(
                tuple(
                    i
                    for j, i in enumerate(node.inputs)
                    if j < control_count or i in used
                )
            )
            # Control pins used only by the enclosing node have no inner wire.
            inner_inputs = [i for i in inputs if i in used]
            left_gutter = max(60.0, _WIRE_PITCH * (len(inner_inputs) + 1))
            right_gutter = max(60.0, _WIRE_PITCH * (len(outputs) + 1))
            width = max(width, left_gutter + children.width + right_gutter)
        height = max(
            children.height + 124 if children else 0,
            76 + 44 * max(len(inputs), len(outputs), 1) + 16 * max(0, len(footers) - 1),
        )
        if width > 100_000 or height > 100_000:
            raise CapabilityError(
                "Q7401: diagram canvas exceeds its layout limit; fold loops or reduce inline_depth"
            )
        kind = (
            "expression"
            if node.kind == "classical" and self.classical == "expressions"
            else node.kind
        )
        parts.append(
            f'<g data-kind="{kind}" data-opcode="{html.escape(node.opcode, quote=True)}" data-direction="left-to-right">'
        )
        parts.append(_rect(0, 0, width, height, fill))
        parts.append(
            _text(
                14,
                23,
                title,
                limit=title_limit,
                size=12,
                compact_call=node.kind == "call",
            )
        )
        parts.append(_text(14, 41, subtitle, limit=35, size=9))
        if node.line is not None:
            parts.append(_text(14, 54, f"compiled source line {node.line}", size=8))
        for row, (label, exact) in enumerate(reversed(footers)):
            parts.append(
                _text(
                    14,
                    height - 13 - 16 * row,
                    label,
                    limit=len(label),
                    size=10,
                    tooltip=exact,
                )
            )
        in_pins = tuple((i, 0.0, 68.0 + index * 44) for index, i in enumerate(inputs))
        out_pins = tuple(
            (i, width, 68.0 + index * 44) for index, i in enumerate(outputs)
        )
        if children is not None:
            cx, cy = left_gutter, 62.0
            # Interior wires precede child surfaces, so routing stays outside gates.
            incoming = _pin_positions(in_pins)
            inbound = []
            for group in input_groups:
                slots = _match_ports([i for i, _, _ in group], incoming)
                for (identifier, x, y), start in zip(group, slots):
                    if start is not None:
                        inbound.append(
                            (identifier, identifier, start, (x + cx, y + cy))
                        )
            parts.append(
                self.interface_wires(
                    inbound,
                    {
                        (x, y): cx - _WIRE_PITCH * (rank + 1)
                        for rank, (_, x, y) in enumerate(
                            pin for pin in in_pins if pin[0] in used
                        )
                    },
                    fill,
                )
            )
            outgoing = _pin_positions(out_pins)
            result_bindings = []
            for pins, pairs in result_groups:
                sources = _match_ports(
                    [source for source, _ in pairs], _pin_positions(pins)
                )
                targets = _match_ports([target for _, target in pairs], outgoing)
                for (source, target), start, end in zip(pairs, sources, targets):
                    if start is not None and end is not None:
                        x, y = start
                        result_bindings.append((source, target, (x + cx, y + cy), end))
            if symbolic_body is None:
                parts.append(
                    self.interface_wires(
                        result_bindings,
                        {
                            (x, y): width - right_gutter + _WIRE_PITCH * (rank + 1)
                            for rank, (_, x, y) in enumerate(out_pins)
                        },
                        fill,
                        outputs=True,
                    )
                )
            elif out_pins:
                # This is a control summary, not an SSA identity edge: zero
                # iterations or an early exit can bypass the displayed yield.
                for _, _, (x, y), (tx, ty) in result_bindings:
                    self.has_loop_result_link = True
                    parts.append(
                        f'<g data-edge="control-summary"><title>Loop result includes zero iterations and exits; the displayed yield is one possible source.</title><path d="M{x},{y} L{tx - 34},{ty}" fill="none" stroke="#748a94" stroke-dasharray="2 4"/></g>'
                    )
                for identifier, x, y in out_pins:
                    parts.append(
                        f'<circle cx="{x - 24}" cy="{y}" r="10" fill="#fff" stroke="{_BORDER}"/>'
                    )
                    parts.append(
                        self.edge(
                            identifier,
                            (x - 14, y),
                            (x, y),
                            annotation=False,
                            interface=True,
                        )
                    )
                parts.append(
                    _text(
                        width - 10,
                        54,
                        "loop result" if len(out_pins) == 1 else "loop results",
                        limit=18,
                        size=10,
                        anchor="end",
                    )
                )
            parts.append(_place(children, cx, cy))
        elif node.kind == "exit":
            for identifier, _, y in in_pins:
                parts.append(
                    self.edge(
                        identifier, (0, y), (width, y), annotation=False, interface=True
                    )
                )
        for identifier, x, y in (*in_pins, *out_pins):
            parts.append(self.pin(identifier, x, y))
        parts.append("</g>")
        return _Scene(width, height, "".join(parts), in_pins, out_pins)

    def scope(
        self,
        nodes: tuple[DisplayNode, ...],
        inputs: tuple[int, ...],
        outputs: tuple[int, ...] | None = None,
        *,
        retained: tuple[int, ...] = (),
        background: str = "#ffffff",
    ) -> _Scene:
        """Connect a source-ordered sequence, including values bypassing operations.

        Args:
            nodes (tuple[DisplayNode, ...]): Native sequence in source order.
            inputs (tuple[int, ...]): Captured or entrypoint values.
            outputs (tuple[int, ...] | None): Bound exit values; None retains the root exit.
            retained (tuple[int, ...]): Relevant symbolic body yields; defaults to empty.
            background (str): Surface color visible between crossing wires.

        Returns:
            _Scene: Connected sequence with local inputs and outputs.

        Raises:
            CapabilityError: If a routing, canvas, or output bound is exceeded.
        """
        wanted = set(outputs or ()) | set(retained)
        reverse_scenes = []
        for node in reversed(nodes):
            if self.classical != "expanded" and node.opcode == "qcore.constant":
                continue
            scene = self.node(
                node, wanted if node.kind != "exit" or outputs is not None else None
            )
            reverse_scenes.append(scene)
            wanted.update(i for i, _, _ in scene.inputs)
        scenes = list(reversed(reverse_scenes))
        used = {i for scene in scenes for i, _, _ in scene.inputs} | set(outputs or ())
        declared = list(self.ports(tuple(i for i in inputs if i in used)))
        known = set(declared)
        for scene in scenes:
            for identifier, _, _ in scene.inputs:
                if identifier not in known:
                    declared.append(identifier)
                    known.add(identifier)
            known.update(i for i, _, _ in scene.outputs)
        in_pins = tuple((i, 0.0, 68.0 + index * 44) for index, i in enumerate(declared))
        origins: dict[int, list[tuple[int, float]]] = {}
        for identifier, _, y in in_pins:
            origins.setdefault(identifier, []).append((-1, y))
        levels = []
        wires = []
        quantum_scope = any(
            self.display.values[i].quantum
            for scene in scenes
            for i, _, _ in (*scene.inputs, *scene.outputs)
        )
        for index, scene in enumerate(scenes):
            # Classical computations and measurements sit below the coherent
            # path. Source order remains the horizontal coordinate.
            coherent_output = any(
                self.display.values[i].quantum for i, _, _ in scene.outputs
            )
            coherent_input = any(
                self.display.values[i].quantum for i, _, _ in scene.inputs
            )
            yy = (
                0.0
                if not quantum_scope
                or coherent_output
                or coherent_input
                and not scene.outputs
                else 180.0
            )
            levels.append(yy)
            sources = _match_ports([i for i, _, _ in scene.inputs], origins)
            for (identifier, _, y), source in zip(scene.inputs, sources):
                assert (
                    source is not None
                )  # Undeclared inputs were added at the scope entrance.
                producer, sy = source
                wires.append(_RegisterWire(identifier, producer, index, sy, yy + y))
            produced: dict[int, list[tuple[int, float]]] = {}
            for identifier, _, y in scene.outputs:
                produced.setdefault(identifier, []).append((index, yy + y))
            origins.update(produced)
        exit_ids = [
            i for i in self.ports(outputs or (), keep_literals=True) if i in origins
        ]
        for index, (identifier, source) in enumerate(
            zip(exit_ids, _match_ports(exit_ids, origins))
        ):
            assert source is not None
            producer, sy = source
            wires.append(
                _RegisterWire(identifier, producer, len(scenes), sy, 68.0 + 44 * index)
            )

        self.work += sum(w.consumer - w.producer + 1 for w in wires)
        if self.work > 1_000_000:
            raise CapabilityError(
                "Q7401: diagram routing exceeds its work limit; fold loops or reduce inline_depth"
            )
        gaps = len(scenes) + 1
        captions = [0.0] * gaps
        departures = [0] * gaps
        arrivals = [0] * gaps
        pin_bottoms = [0.0] * gaps
        endpoints: list[list[tuple[float, _RegisterWire]]] = [[] for _ in range(gaps)]
        slope_spans = [0.0] * gaps
        for wire in wires:
            left, right = wire.producer + 1, wire.consumer
            endpoints[left].append((wire.start_y, wire))
            endpoints[right].append((wire.end_y, wire))
            pin_bottoms[left] = max(pin_bottoms[left], wire.start_y)
            pin_bottoms[right] = max(pin_bottoms[right], wire.end_y + 15)
            if left == right and wire.start_y != wire.end_y:
                delta = abs(wire.end_y - wire.start_y)
                slope_spans[left] = max(slope_spans[left], min(152, max(44, delta / 2)))
        box_bottoms = [s.height + y for s, y in zip(scenes, levels)]
        # For a long wire each gap contains at most one of its own endpoints.
        # The top two therefore suffice to find the highest other connection.
        top_connections = [
            heapq.nsmallest(2, group, key=lambda pin: pin[0]) for group in endpoints
        ]
        # Bypasses occupy distinct vertical channels at both ends. Reuse their
        # horizontal lanes after their final column. Each lane clears only the
        # boxes and pins it actually passes.
        active: list[tuple[int, int]] = []
        occupied = bytearray(100_000 // _WIRE_PITCH + 1)
        bottom_track = 0
        for wire in sorted(wires, key=lambda w: (w.producer, w.start_y)):
            left = wire.producer + 1
            right = wire.consumer
            text_span, bus_span, _ = _wire_label_spans(self.display.values[wire.value])
            captions[right] = max(captions[right], text_span + bus_span)
            if left == right:
                continue
            # A register can pass straight above classical work when the boxes,
            # other wires and their captions all lie below that horizontal run.
            if (
                wire.start_y == wire.end_y
                and all(wire.start_y + 8 < top for top in levels[left:right])
                and all(
                    wire.start_y + 22 < y
                    for group in top_connections[left : right + 1]
                    for y, other in group
                    if other is not wire
                )
            ):
                continue
            while active and active[0][0] < left:
                _, free = heapq.heappop(active)
                occupied[free] = 0
            floor = max(
                max(box_bottoms[left:right]), max(pin_bottoms[left : right + 1])
            )
            wire.lane = occupied.find(b"\0", math.ceil((floor + 16) / _WIRE_PITCH))
            if wire.lane < 0:
                raise CapabilityError(
                    "Q7401: diagram canvas exceeds its layout limit; fold loops or reduce inline_depth"
                )
            occupied[wire.lane] = 1
            bottom_track = max(bottom_track, _WIRE_PITCH * (wire.lane + 1))
            heapq.heappush(active, (right, wire.lane))
            wire.departure = departures[left]
            departures[left] += 1
        for wire in sorted((w for w in wires if w.lane >= 0), key=lambda w: w.end_y):
            right = wire.consumer
            wire.arrival = arrivals[right]
            arrivals[right] += 1
        neighbors: list[list[_RegisterWire]] = [[] for _ in range(gaps)]
        for wire in wires:
            if wire.producer + 1 == wire.consumer:
                neighbors[wire.consumer].append(wire)
        for index, group in enumerate(neighbors):
            channel_width = _separate_reordered_pins(group)
            if channel_width:
                slope_spans[index] = channel_width

        gap_starts = []
        gap_ends = []
        arrival_starts = []
        bend_starts = []
        bend_ends = []
        cursor = 0.0
        for index in range(gaps):
            gap_starts.append(cursor)
            # From left to right, one gap holds departing verticals, adjacent
            # curves, arriving verticals, then captions. A curve cannot graze
            # a vertical channel belonging to a different value.
            lead = _WIRE_PITCH * departures[index]
            if departures[index] and slope_spans[index]:
                lead += _BEND_CLEARANCE
            bend_starts.append(cursor + lead)
            bend_ends.append(cursor + lead + slope_spans[index])
            # Without a curve, the first arrival follows the last departure
            # directly. Keep one pitch between them and before the first track.
            first_arrival = _BEND_CLEARANCE if slope_spans[index] else _WIRE_PITCH
            arrival_starts.append(bend_ends[-1] + first_arrival)
            arrival_span = (
                first_arrival + _WIRE_PITCH * (arrivals[index] - 1)
                if arrivals[index]
                else 0
            )
            cursor += max(
                44.0, lead + slope_spans[index] + arrival_span + 16 + captions[index]
            )
            gap_ends.append(cursor)
            if index < len(scenes):
                cursor += scenes[index].width
        width = max(328.0, cursor)
        gap_ends[-1] = width
        height = max(
            [
                100.0 + 44 * max(len(declared), len(exit_ids)),
                bottom_track,
                *box_bottoms,
            ]
        )
        if width > 100_000 or height > 100_000:
            raise CapabilityError(
                "Q7401: diagram canvas exceeds its layout limit; fold loops or reduce inline_depth"
            )
        parts = _SvgParts()
        by_value: dict[int, list[_RegisterWire]] = {}
        for wire in wires:
            by_value.setdefault(wire.value, []).append(wire)
        painted = [False] * gaps
        for identifier, uses in by_value.items():
            # Paint all branches of one value together. The narrow background
            # stroke cuts a gap in other values only where their paths cross.
            strokes = _SvgParts()
            trunks: dict[tuple[float, float], dict[float, set[float]]] = {}
            for wire in uses:
                left, right = wire.producer + 1, wire.consumer
                sx, tx = gap_starts[left], gap_ends[right]
                start, end = (sx, wire.start_y), (tx, wire.end_y)
                next_y = wire.end_y
                if wire.turn >= 0:
                    # Offset the outgoing horizontal runs by half a pin pitch
                    # so none can coincide with an arriving wire's final run.
                    lead = bend_starts[left]
                    offset_y = wire.start_y + _TURN_OFFSET_Y
                    turn = lead + 16 + _BEND_CLEARANCE + _WIRE_PITCH * wire.turn
                    path = (
                        f"M{sx},{wire.start_y} L{lead},{wire.start_y} L{lead + 16},{offset_y} "
                        f"L{turn},{offset_y} L{turn},{wire.end_y} L{tx},{wire.end_y}"
                    )
                    if len(uses) > 1:
                        trunks.setdefault((lead + 16, offset_y), {}).setdefault(
                            turn, set()
                        ).add(next_y)
                    departure, next_y = lead, offset_y
                elif wire.lane < 0:
                    path = _wire_path(start, end, bend_starts[left], bend_ends[left])
                    departure = tx if wire.start_y == wire.end_y else bend_starts[left]
                else:
                    departure = sx + _WIRE_PITCH * (departures[left] - wire.departure)
                    track = _WIRE_PITCH * wire.lane
                    next_y = track
                    arrival = arrival_starts[right] + _WIRE_PITCH * wire.arrival
                    path = (
                        f"M{sx},{wire.start_y} L{departure},{wire.start_y} L{departure},{track} "
                        f"L{arrival},{track} L{arrival},{wire.end_y} L{tx},{wire.end_y}"
                    )
                if any(painted[left : right + 1]):
                    parts.append(
                        f'<path d="{path}" fill="none" stroke="{background}" stroke-width="{_CROSSING_WIDTH}" pointer-events="none"/>'
                    )
                strokes.append(self.edge(identifier, start, end, path=path))
                if len(uses) > 1:
                    trunks.setdefault(start, {}).setdefault(departure, set()).add(
                        next_y
                    )
            parts.append("".join(strokes))
            for (sx, y), branches in trunks.items():
                last = max(branches)
                for x, targets in branches.items():
                    if x > sx and (x < last or len(targets) > 1):
                        color = (
                            _QUANTUM
                            if self.display.values[identifier].quantum
                            else _CLASSICAL
                        )
                        parts.append(
                            f'<circle data-value="{identifier}" data-junction="true" cx="{x}" cy="{y}" r="2.8" fill="{color}"/>'
                        )
            for wire in uses:
                painted[wire.producer + 1 : wire.consumer + 1] = [True] * (
                    wire.consumer - wire.producer
                )
        for scene, xx, yy in zip(scenes, gap_ends, levels):
            parts.append(_place(scene, xx, yy))
        for identifier, x, y in in_pins:
            parts.append(self.pin(identifier, x, y))
        out_pins = tuple((i, width, 68.0 + 44 * k) for k, i in enumerate(exit_ids))
        for identifier, x, y in out_pins:
            parts.append(self.pin(identifier, x, y))
        return _Scene(width, height, "".join(parts), in_pins, out_pins)


def _time_axis(x: float, y: float) -> str:
    """Draw the time-axis label with a right arrow that needs no font glyph.

    Args:
        x (float): Left edge of the label in SVG units.
        y (float): Text baseline in SVG units.

    Returns:
        str: An accessible SVG group containing the caption and arrow.
    """
    return (
        f'<g transform="translate({x},{y})" role="img"><title>Time runs left to right</title>'
        + _text(0, 0, "Time")
        + '<path d="M30,-4 H42 M38,-8 L42,-4 L38,0" fill="none" stroke="#22343d" '
        'stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/></g>'
    )


def _heading_width(title: str, legend: str, legend_inset: float = 0) -> float:
    """Reserve horizontal space for the two lines above a diagram.

    Args:
        title (str): Diagram name displayed in 16-unit type, up to 130 characters.
        legend (str): Explanation displayed in 11-unit type.
        legend_inset (float): Space before the legend, in SVG units. Defaults to zero.

    Returns:
        float: Header width including both 24-unit margins.
    """
    return 48.0 + max(min(len(title), 130) * 16, legend_inset + len(legend) * 7)


def _svg_document(width: float, height: float, content: str, label: str) -> str:
    """Wrap the rendered geometry in an accessible standalone SVG.

    Args:
        width (float): Canvas width.
        height (float): Canvas height.
        content (str): Escaped generated SVG elements.
        label (str): Accessible document title.

    Returns:
        str: Complete SVG.

    Raises:
        CapabilityError: If the SVG exceeds its output budget.
    """
    result = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">'
        f"<title>{html.escape(_xml_safe_label(label))}</title><style>text{{font-family:system-ui,sans-serif;fill:#22343d}}</style>"
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>{content}</svg>'
    )
    if len(result.encode()) > _MAX_SVG_BYTES:
        raise CapabilityError("Q7401: rendered SVG exceeds its output limit")
    return result


def render_svg(display: Display, classical: str) -> str:
    """Lay out typed dataflow ports and structured regions from native facts.

    Args:
        display (Display): Verified native projection.
        classical (str): expressions or expanded.

    Returns:
        str: Standalone SVG with connected typed logical buses.

    Raises:
        CapabilityError: If the rendering exceeds its output budget.
    """
    layout = _Layout(display, classical)
    layout.collect_literals(display.nodes)
    scene = layout.scope(display.nodes, display.inputs)
    parts = _SvgParts()
    legend = "solid: quantum bus / width · dashed: classical dependency"
    if layout.has_loop_result_link:
        legend += " · dotted: possible loop result"
    parts.append(_text(24, 28, display.entrypoint, limit=130, size=16))
    parts.append(_time_axis(24, 49))
    parts.append(_text(24 + _TIME_AXIS_WIDTH, 49, legend, limit=140, size=11))
    parts.append(_place(scene, 24, 76))
    return _svg_document(
        max(
            scene.width + 48,
            _heading_width(display.entrypoint, legend, _TIME_AXIS_WIDTH),
        ),
        scene.height + 100,
        "".join(parts),
        display.entrypoint,
    )


def _parameter_terms(
    value: ClassicalExpr | tuple[CircuitValue, ...],
    *,
    compact: bool,
    elide_operands: bool,
) -> Iterator[CircuitValue]:
    """Yield mathematical punctuation and immediate operands in display order.

    Args:
        value (ClassicalExpr | tuple): Native expression or aggregate.
        compact (bool): Show signed numeric literals and at most four operands.
        elide_operands (bool): Replace children at the caption's nesting limit.

    Yields:
        CircuitValue: Text fragments and operands to expand at the next level.
    """
    if isinstance(value, ClassicalExpr):
        name = value.opcode.split(".")[-1]
        items = value.operands
    else:
        name, items = "", value
    if name == "neg" and len(items) == 1:
        item = items[0]
        if compact and not elide_operands and isinstance(item, (int, float)):
            yield -item
            return
        negative = isinstance(item, (float, int)) and str(item).startswith("-")
        negative |= (
            isinstance(item, ClassicalExpr) and item.opcode.split(".")[-1] == "neg"
        )
        yield "−(" if negative else "−"
        if elide_operands:
            yield "…"
        else:
            yield item
        if negative:
            yield ")"
        return
    infix = {"add": "+", "sub": "-", "mul": "*", "truediv": "/"}
    symbols = {
        "eq": "==",
        "ne": "!=",
        "lt": "<",
        "le": "<=",
        "gt": ">",
        "ge": ">=",
        "in": "in",
        "not_in": "not in",
    }
    operators: tuple = ()
    if isinstance(value, ClassicalExpr) and name == "compare_chain" and items:
        comparison = dict(value.attributes.entries)["operators"]
        assert isinstance(comparison, tuple)
        operators = comparison
    if name in infix and len(items) == 2:
        operators = (infix[name],)
    yield "(" if operators else name + "("
    for index, item in enumerate(items):
        if compact and index == 4:
            yield " …" if operators else ", …"
            break
        if index:
            if operators:
                op = str(operators[index - 1])
                yield " " + symbols.get(op, op) + " "
            else:
                yield ", "
        if elide_operands:
            yield "…"
        else:
            yield item
    yield ")"


def _parameter_label(
    value: CircuitValue | ScalarParameter, *, compact: bool = False
) -> str:
    """Format a native parameter, keeping its full expression for the tooltip.

    Args:
        value (CircuitValue | ScalarParameter): Already derived circuit operand.
        compact (bool): Round long reals and bound caption length, width and depth.
            The default retains every operand at its original precision.

    Returns:
        str: Mathematical parameter notation.

    Raises:
        CapabilityError: If the output or expression traversal exceeds its budget.
    """
    # Iterators stream wide operands and deep trees without recursion or copying
    # growing strings at every level. A shared subexpression may occur many times.
    root = value.value if isinstance(value, ScalarParameter) else value
    pending: list[Iterator[CircuitValue]] = [iter((root,))]
    parts = _SvgParts()
    rounded = False
    visits = 0
    while pending:
        for item in pending[-1]:
            visits += 1
            if visits > 1_000_000:
                raise CapabilityError(
                    "Q7401: parameter expression exceeds its presentation limit"
                )
            if isinstance(item, (ClassicalExpr, tuple)):
                pending.append(
                    _parameter_terms(
                        item,
                        compact=compact,
                        elide_operands=compact and len(pending) >= 6,
                    )
                )
                break
            if isinstance(item, ParameterValue):
                parts.append(item.name)
                for index in item.path:
                    parts.append(f"[{index}]")
            elif isinstance(item, MeasurementBit):
                parts.append(f"m{item.index}")
            elif compact and isinstance(item, float):
                label, changed = _compact_real(item, str(item))
                rounded |= changed
                parts.append(label)
            elif item is None or isinstance(item, (bool, int, float, complex, str)):
                parts.append(str(item))
            else:
                parts.append(type(item).__name__)
        else:
            pending.pop()
    text = "".join(parts)
    if compact:
        text = _abbreviate(text, 120)
    return "≈" + text if rounded else text


def _gate_operands(
    instruction: CircuitInstruction,
) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    """Return the gate glyph, all controls and the actual targets for drawing.

    Args:
        instruction (CircuitInstruction): Native instruction with an intrinsic
            opcode and any controls supplied by its calling circuit.

    Returns:
        tuple[str, tuple[int, ...], tuple[int, ...]]: Glyph, control lanes and target lanes.
    """
    name = instruction.opcode.split(".")[-1]
    glyphs = {"cx": "x", "ccx": "x", "cz": "z", "cp": "p"}
    if name in glyphs:
        return (
            glyphs[name],
            (*instruction.controls, *instruction.qubits[:-1]),
            instruction.qubits[-1:],
        )
    return name, instruction.controls, instruction.qubits


def _gate_annotation(instruction: CircuitInstruction, *, compact: bool) -> str:
    """Describe one gate's parameters or its native measurement bits.

    Args:
        instruction (CircuitInstruction): Gate with its ordered native operands.
        compact (bool): Use compact numeric captions for a visible label.

    Returns:
        str: Annotation including the operation name for gates without targets.
    """
    name = instruction.opcode.split(".")[-1]
    if name == "measure":
        return ", ".join(f"m{bit}" for bit in instruction.parameters)
    pieces = _SvgParts()
    for index, value in enumerate(instruction.parameters):
        if index:
            pieces.append(", ")
        if compact and index == 3:
            pieces.append("…")
            break
        pieces.append(_parameter_label(value, compact=compact))
    parameters = "".join(pieces)
    if instruction.qubits or instruction.regions:
        return parameters
    return f"{name}({parameters})" if parameters else name


def _condition_bits(value: CircuitValue | ScalarParameter, depth: int = 0) -> set[int]:
    """Read measurement identities referenced by a native condition expression.

    Args:
        value (CircuitValue | ScalarParameter): Native condition tree.
        depth (int): Current expression depth; defaults to zero.

    Returns:
        set[int]: Referenced native measurement bit identities.

    Raises:
        CapabilityError: If condition presentation exceeds its work or nesting bound.
    """
    pending = [(value, depth)]
    seen: set[int] = set()
    bits: set[int] = set()
    visits = 0
    while pending:
        current, level = pending.pop()
        visits += 1
        if level > 32 or visits > 1_000_000:
            raise CapabilityError(
                "Q7401: circuit condition exceeds its presentation limit"
            )
        if isinstance(current, MeasurementBit):
            bits.add(current.index)
        elif id(current) not in seen:
            seen.add(id(current))
            if isinstance(current, ScalarParameter):
                pending.append((current.value, level + 1))
            else:
                operands = (
                    current.operands
                    if isinstance(current, ClassicalExpr)
                    else current
                    if isinstance(current, tuple)
                    else ()
                )
                if len(pending) + len(operands) > 1_000_000:
                    raise CapabilityError(
                        "Q7401: circuit condition exceeds its presentation limit"
                    )
                pending.extend((operand, level + 1) for operand in operands)
    return bits


@dataclass
class _MeasurementWires:
    """Collect the taps on each measurement wire before drawing its shared trunk.

    Attributes:
        tracks (dict[int, float]): Horizontal routing height for each used bit.
        sources (dict[int, tuple[float, float, float]]): Source x, y and turning x.
        incoming (dict[int, float]): Left-boundary pins for upstream measurements.
        taps (dict): Destinations grouped by bit, source and turning column.
    """

    tracks: dict[int, float]
    sources: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    incoming: dict[int, float] = field(default_factory=dict)
    taps: dict[
        tuple[int, tuple[float, float, float]],
        dict[float, list[tuple[float, float, bool]]],
    ] = field(default_factory=dict)

    def connect(
        self, bit: int, x: float, y: float, *, condition: bool, inset: float = 8
    ) -> None:
        """Register a consumer on its source's shared bit wire.

        Args:
            bit (int): Circuit measurement identifier.
            x (float): Destination pin's horizontal coordinate.
            y (float): Destination pin's vertical coordinate.
            condition (bool): Whether this pin consumes a predicate operand.
            inset (float): Horizontal clearance before the destination.
        """
        track = self.tracks[bit]
        if bit not in self.sources:
            self.incoming[bit] = track
        source = self.sources.get(bit, (0.0, track, 0.0))
        taps = self.taps.setdefault((bit, source), {})
        turn = x - inset if y != track else x
        taps.setdefault(turn, []).append((x, y, condition))

    def render(self) -> str:
        """Draw each shared segment once, marking actual fan-out points.

        Returns:
            str: Bit wires and their predicate endpoints in SVG.
        """
        parts = _SvgParts()
        for (bit, (sx, sy, source_turn)), columns in self.taps.items():
            track = self.tracks[bit]

            def segment(
                x1: float, y1: float, x2: float, y2: float, condition: bool = False
            ) -> None:
                """Draw one straight bit segment and its optional terminal."""
                attr = "data-condition-bit" if condition else "data-routed-bit"
                if (x1, y1) != (x2, y2) or condition:
                    parts.append(
                        f'<g {attr}="m{bit}"><title>m{bit}</title>'
                        f'<path d="M{x1},{y1} L{x2},{y2}" fill="none" '
                        f'stroke="{_CLASSICAL}"{_CLASSICAL_DASH_STYLE}/>'
                    )
                    if condition:
                        parts.append(
                            f'<circle cx="{x2}" cy="{y2}" r="3" fill="#fff" stroke="{_CLASSICAL}"/>'
                        )
                    parts.append("</g>")

            def junction(x: float, y: float) -> None:
                """Mark a genuine branch of the same measured bit."""
                parts.append(
                    f'<circle data-bit-junction="m{bit}" cx="{x}" cy="{y}" r="2.4" fill="{_CLASSICAL}"/>'
                )

            segment(sx, sy, source_turn, sy)
            segment(source_turn, sy, source_turn, track)
            previous_x = source_turn
            last_column = max(columns)
            for turn, destinations in sorted(columns.items()):
                segment(previous_x, track, turn, track)
                levels: dict[float, list[tuple[float, bool]]] = {}
                for x, y, condition in destinations:
                    levels.setdefault(y, []).append((x, condition))
                if turn < last_column and any(y != track for y in levels):
                    junction(turn, track)
                previous_y = track
                last_level = min(levels)
                for y in sorted(levels, reverse=True):
                    segment(turn, previous_y, turn, y)
                    if y != track and y != last_level:
                        junction(turn, y)
                    for x, condition in levels[y]:
                        segment(turn, y, x, y, condition)
                    previous_y = y
                previous_x = turn
        return "".join(parts)


@dataclass
class _CircuitSlot:
    """Sized instruction and branch geometry on the horizontal time axis.

    Attributes:
        instruction (CircuitInstruction): Native instruction and ordered wires.
        width (float): Horizontal space including all labels and branches.
        regions (list[_Scene]): Child alternatives with their measurement pins.
        bits (set[int]): Measurement bits consumed by this instruction's predicate.
        predicate (str): Visible condition expression.
        annotation (str): Parameter or measurement labels.
        side_caption (bool): Place the caption beside a control line spanning the target.
        inset (float): Space for wires connecting to child input pins.
        gutter (float): Space before the frame for incoming predicate wires.
        input_offsets (dict[int, int]): One routing column per bit used inside the frame.
        arm_lanes (tuple[int, ...]): Ordered qubits used by either alternative.
    """

    instruction: CircuitInstruction
    width: float
    regions: list[_Scene]
    bits: set[int]
    predicate: str
    annotation: str
    side_caption: bool
    inset: float
    gutter: float
    input_offsets: dict[int, int]
    arm_lanes: tuple[int, ...]


@dataclass
class _CircuitLayout:
    """Place native concrete instructions and exclusive regions on one time axis.

    Attributes:
        circuit (CircuitProgram): Native concrete projection.
        limit (int): Maximum visited instruction count.
        visits (int): Instruction count consumed by the layout.
        routing_work (int): Lane/slot combinations consumed across all regions.
    """

    circuit: CircuitProgram
    limit: int
    visits: int = 0
    routing_work: int = 0

    def branch_lanes(self, regions: tuple[CircuitBlock, ...]) -> tuple[int, ...]:
        """Find the qubit lanes that actually participate in a conditional.

        Args:
            regions (tuple[CircuitBlock, ...]): Native alternative blocks.

        Returns:
            tuple[int, ...]: Physical lane indices in circuit order, shared by
            all alternatives, including alternatives with no gates.

        Raises:
            CapabilityError: If traversing nested operations exceeds the work limit.
        """
        pending = list(regions)
        used: set[int] = set()
        while pending:
            for instruction in pending.pop().instructions:
                self.routing_work += (
                    1 + len(instruction.qubits) + len(instruction.controls)
                )
                if self.routing_work > 1_000_000:
                    raise CapabilityError(
                        "Q7401: concrete routing exceeds its work limit"
                    )
                used.update(instruction.qubits)
                used.update(instruction.controls)
                pending.extend(instruction.regions)
        return tuple(sorted(used))

    def block(
        self,
        block: CircuitBlock,
        caption: str | None = None,
        depth: int = 0,
        downstream: set[int] | None = None,
        lanes: tuple[int, ...] | None = None,
    ) -> _Scene:
        """Draw a native block, anchoring alternatives at their parent instruction.

        Args:
            block (CircuitBlock): Already lowered native instructions.
            caption (str | None): Scope caption for a nested block. The root
                block displays the time axis when omitted.
            depth (int): Regional nesting depth; defaults to zero.
            downstream (set[int] | None): Bits needed after this block. The
                returned scene exposes only those measurements as output pins.
            lanes (tuple[int, ...] | None): Ordered qubits visible in this block.
                The root displays the entire circuit register.

        Returns:
            _Scene: Horizontal circuit geometry in local coordinates.

        Raises:
            CapabilityError: If an instruction, canvas, or output bound is exceeded.
        """
        if depth > 32:
            raise CapabilityError("Q7401: concrete view exceeds its nesting limit")
        slots = []
        width = 100.0
        indices = range(self.circuit.width) if lanes is None else lanes
        lane_height = max(1, len(indices)) * 40 + 100.0
        # Each block draws every lane through its instruction slots. Bound that
        # product before constructing SVG fragments, including nested regions.
        self.routing_work += len(indices) * (len(block.instructions) + 1)
        self.routing_work += len(downstream) if downstream else 0
        if self.routing_work > 1_000_000:
            raise CapabilityError("Q7401: concrete routing exceeds its work limit")
        if lane_height > 100_000:
            raise CapabilityError("Q7401: concrete canvas exceeds its layout limit")
        lane_y = {qubit: 68 + row * 40 for row, qubit in enumerate(indices)}
        branch_height = 0.0
        used_bits: set[int] = set()
        outgoing: set[int] = set()
        needed = set(downstream or ())
        for instruction in reversed(block.instructions):
            self.visits += 1
            if self.visits > self.limit:
                raise CapabilityError("Q7401: concrete view exceeds its output limit")
            name = instruction.opcode.split(".")[-1]
            arm_lanes = self.branch_lanes(instruction.regions)
            regions = [
                self.block(
                    region,
                    ("true" if i == 0 else "false")
                    if name == "if"
                    else f"{name} · region {i}",
                    depth + 1,
                    needed,
                    arm_lanes,
                )
                for i, region in enumerate(instruction.regions)
            ]
            annotation = _gate_annotation(instruction, compact=True)
            condition = instruction.condition
            predicate = (
                ""
                if condition is None
                else _abbreviate("if " + _parameter_label(condition), 96)
            )
            bits = set() if condition is None else _condition_bits(condition)
            used_bits.update(bits)
            produced_bits = {bit for region in regions for bit, _, _ in region.outputs}
            if name == "measure":
                produced_bits.update(
                    bit for bit in instruction.parameters if isinstance(bit, int)
                )
            if downstream:
                outgoing.update(downstream.intersection(produced_bits))
            needed.difference_update(produced_bits)
            inputs = {bit for region in regions for bit, _, _ in region.inputs}
            used_bits.update(inputs)
            needed.update(inputs)
            needed.update(bits)
            input_offsets = {
                bit: 8 * (len(inputs) - i) for i, bit in enumerate(sorted(inputs))
            }
            inset = max(60.0, len(inputs) * 8 + 16)
            if len(bits) > 1:
                lane_height = max(
                    lane_height, 122.0 + max(0, len(indices) - 1) * 40 + 16 * len(bits)
                )
            clearance = max(80.0, 24 + 8 * len(produced_bits))
            _, controls, targets = _gate_operands(instruction)
            side_caption = bool(controls and targets) and (
                min(controls) < min(targets) and max(targets) < max(controls)
            )
            slot_width = max(
                108.0,
                24 + (20 if side_caption else 10) * min(96, len(annotation)),
                24 + 12 * min(96, len(predicate)),
                max(
                    (region.width + inset + clearance for region in regions), default=0
                ),
            )
            gutter = max(24, 14 + 12 * len(bits)) if regions or bits else 0
            slots.append(
                _CircuitSlot(
                    instruction,
                    slot_width,
                    regions,
                    bits,
                    predicate,
                    annotation,
                    side_caption,
                    inset,
                    gutter,
                    input_offsets,
                    arm_lanes,
                )
            )
            width += gutter + slot_width
            branch_height = max(
                branch_height, sum(region.height + 30 for region in regions)
            )
            if width > 100_000 or lane_height + branch_height > 100_000:
                raise CapabilityError("Q7401: concrete canvas exceeds its layout limit")
        slots.reverse()
        used_bits.update(outgoing)
        # A bit used after a branch must bypass its entire frame, including
        # nested alternatives, before turning towards its destination.
        frame_bottom = lane_height + branch_height
        tracks = {
            bit: frame_bottom + 8 + 14 * index
            for index, bit in enumerate(sorted(used_bits))
        }
        height = frame_bottom + (14 * len(tracks) + 8 if tracks else 0)
        if height > 100_000:
            raise CapabilityError("Q7401: concrete canvas exceeds its layout limit")
        classical = _MeasurementWires(tracks)
        width = max(250.0, width)
        parts = _SvgParts()
        parts.append(
            _time_axis(14, 22) if caption is None else _text(14, 22, caption, limit=80)
        )
        if not slots:
            message = "No circuit instructions" if depth == 0 else "No operations"
            parts.append(_text(14, 44, message))
        for qubit, yy in lane_y.items():
            parts.append(_text(14, yy - 7 if depth else yy + 4, f"q{qubit}", size=11))
            previous = 0.0 if depth else 50.0
            left = 70.0
            for slot in slots:
                left += slot.gutter
                if slot.regions:
                    parts.append(_line(previous, yy, left, yy))
                    previous = left + slot.width
                left += slot.width
            parts.append(_line(previous, yy, width - 10, yy))
            if depth:
                parts.append(
                    _text(width - 10, yy - 7, f"q{qubit}", size=11, anchor="end")
                )
        left = 70.0
        for slot in slots:
            left += slot.gutter
            instruction = slot.instruction
            slot_width = slot.width
            regions = slot.regions
            name = instruction.opcode.split(".")[-1]
            bit_pins = {}
            for index, bit in enumerate(sorted(slot.bits)):
                pin_y = 48 if regions else lane_height - 12
                if len(slot.bits) > 1:
                    pin_y = 91 + max(0, len(indices) - 1) * 40 + 16 * index
                    bit_pins[bit] = pin_y
                classical.connect(
                    bit,
                    left,
                    pin_y,
                    condition=True,
                    inset=12 * (len(slot.bits) - index),
                )
            parts.append(
                f'<g data-gate="{html.escape(name, quote=True)}" data-direction="left-to-right" data-x="{left}">'
            )
            if regions:
                parts.append(
                    _rect(
                        left,
                        30,
                        slot_width,
                        lane_height
                        + sum(region.height + 30 for region in regions)
                        - 40,
                        "#eef5f7",
                    )
                )
                parts.append(
                    _text(
                        left + 12,
                        48,
                        slot.predicate or name,
                        limit=96,
                        tooltip=("if " + _parameter_label(instruction.condition))
                        if instruction.condition is not None
                        else name,
                    )
                )
                for bit, pin_y in bit_pins.items():
                    parts.append(_text(left + 8, pin_y + 4, f"m{bit}", size=11))
                participants = set(slot.arm_lanes)
                for qubit, yy in lane_y.items():
                    if qubit in participants:
                        # A conditional is one operation on these qubits. Its
                        # alternatives are subcircuits with the same named ports.
                        for xx, shift, anchor in (
                            (left, 10, "start"),
                            (left + slot_width, -10, "end"),
                        ):
                            parts.append(
                                f'<circle data-branch-port="q{qubit}" cx="{xx}" cy="{yy}" '
                                f'r="3" fill="white" stroke="{_QUANTUM}"/>'
                            )
                            parts.append(
                                _text(
                                    xx + shift,
                                    yy + 4,
                                    f"q{qubit}",
                                    size=11,
                                    anchor=anchor,
                                )
                            )
                    else:
                        parts.append(_line(left, yy, left + slot_width, yy))
                if name == "if":
                    parts.append(
                        _text(left + 12, lane_height - 16, "One arm runs", size=11)
                    )
                ry = lane_height
                produced = {}
                entry = left + slot.inset
                rejoin = entry + max(region.width for region in regions) - 10
                for region in regions:
                    parts.append(_place(region, entry, ry))
                    for bit, x, y in region.inputs:
                        classical.connect(
                            bit,
                            entry + x,
                            ry + y,
                            condition=False,
                            inset=slot.input_offsets[bit],
                        )
                    for bit, x, y in region.outputs:
                        turn = rejoin + 16 + 8 * len(produced)
                        produced[bit] = (entry + x, ry + y, turn)
                    ry += region.height + 30
                classical.sources.update(produced)
            else:
                xx = left + slot_width / 2
                qubits = (*instruction.controls, *instruction.qubits)
                if qubits:
                    parts.append(
                        _line(xx, lane_y[min(qubits)], xx, lane_y[max(qubits)])
                    )
                glyph, controls, targets = _gate_operands(instruction)
                if name == "measure":
                    for bit, qubit in zip(instruction.parameters, instruction.qubits):
                        if isinstance(bit, int):
                            classical.sources[bit] = (xx, lane_y[qubit] + 13, xx)
                if slot.annotation and targets:
                    # Keep the parameter on the target side of a controlled gate.
                    top = min(targets)
                    if controls and min(controls) < top:
                        annotation_y = lane_y[max(targets)] + 25
                    else:
                        annotation_y = lane_y[top] - 20
                    parts.append(
                        _text(
                            xx + 7 if slot.side_caption else xx,
                            annotation_y,
                            slot.annotation,
                            limit=96,
                            size=10,
                            anchor="start" if slot.side_caption else "middle",
                            tooltip=_gate_annotation(instruction, compact=False),
                        )
                    )
                for qubit in controls:
                    parts.append(
                        f'<circle data-control="q{qubit}" cx="{xx}" cy="{lane_y[qubit]}" r="4" fill="{_QUANTUM}"/>'
                    )
                for qubit in targets:
                    yy = lane_y[qubit]
                    if glyph == "x" and controls:
                        parts.append(
                            f'<circle data-target="q{qubit}" cx="{xx}" cy="{yy}" r="10" fill="#fff" stroke="{_QUANTUM}"/>'
                        )
                        parts.append(_line(xx - 10, yy, xx + 10, yy))
                        parts.append(_line(xx, yy - 10, xx, yy + 10))
                    else:
                        parts.append(_rect(xx - 32, yy - 13, 64, 26))
                        parts.append(
                            _text(xx, yy + 4, glyph, limit=8, size=11, anchor="middle")
                        )
                if not targets:
                    # A global phase has no target lane. Attach its caption
                    # to its controls, or leave it above the entire register.
                    center_y = lane_y[min(controls)] - 24 if controls else 44
                    if controls:
                        parts.append(
                            _line(xx, center_y + 10, xx, lane_y[min(controls)] - 4)
                        )
                    parts.append(_rect(left + 6, center_y - 10, slot_width - 12, 20))
                    parts.append(
                        _text(
                            xx,
                            center_y + 4,
                            slot.annotation,
                            limit=96,
                            size=10,
                            anchor="middle",
                            tooltip=_gate_annotation(instruction, compact=False),
                        )
                    )
                if instruction.condition is not None:
                    parts.append(
                        _text(
                            xx,
                            lane_height - 10,
                            slot.predicate,
                            limit=96,
                            tooltip="if " + _parameter_label(instruction.condition),
                            size=10,
                            anchor="middle",
                        )
                    )
            parts.append("</g>")
            left += slot.width
        for bit in sorted(outgoing):
            classical.connect(bit, width, tracks[bit], condition=False)
        parts.append(classical.render())
        return _Scene(
            width,
            height,
            "".join(parts),
            tuple((bit, 0.0, y) for bit, y in classical.incoming.items()),
            tuple((bit, width, tracks[bit]) for bit in sorted(outgoing)),
        )


def render_circuit(circuit: CircuitProgram, limit: int) -> str:
    """Draw a continuous horizontal circuit using authoritative native placement.

    Args:
        circuit (CircuitProgram): Authoritative concrete projection.
        limit (int): Maximum rendered instruction/region count.

    Returns:
        str: Standalone SVG with source-ordered qubit lanes.

    Raises:
        CapabilityError: If an instruction, canvas, or output bound is exceeded.
    """
    scene = _CircuitLayout(circuit, limit).block(circuit.body)
    parts = _SvgParts()
    title = circuit.name + " · concrete qubit view"
    legend = (
        "mN identifies a measurement bit; it does not show an observed outcome."
        if circuit.measurement_count
        else ""
    )
    parts.append(_text(24, 28, title, limit=130, size=16))
    if legend:
        parts.append(_text(24, 46, legend, limit=100, size=11))
    parts.append(_place(scene, 20, 62))
    return _svg_document(
        max(scene.width + 40, _heading_width(title, legend)),
        scene.height + 80,
        "".join(parts),
        circuit.name,
    )


def render_html(
    entrypoint: str,
    variants: dict[str, str],
    unavailable: dict[str, str],
    loops: str,
    classical: str,
    wires: str,
) -> str:
    """Create a portable viewer whose controls only change presentation.

    Args:
        entrypoint (str): Selected callable name.
        variants (dict[str, str]): Available loop/classical SVG combinations.
        unavailable (dict[str, str]): Native reasons an alternative is unavailable.
        loops (str): Initial loop display.
        classical (str): Initial classical display.
        wires (str): Register or concrete-qubit view.

    Returns:
        str: Self-contained HTML document with an initially visible SVG.

    Raises:
        CapabilityError: If combined alternatives exceed the HTML output budget.
    """
    identifier = "qamomile-" + uuid.uuid4().hex
    heading = html.escape(_xml_safe_label(entrypoint))
    unavailable = {
        mode: _xml_safe_label(reason) for mode, reason in unavailable.items()
    }
    initial = f"{loops}:{classical}"
    footer = (
        "Time runs left to right. Alternatives share an instruction position; scroll horizontally or use Fit to inspect the whole circuit."
        if wires == "qubits"
        else unavailable.get(
            "expanded",
            "Time runs left to right. Select a wire to follow its uses. Scroll horizontally or use Fit; branch alternatives are exclusive.",
        )
    )
    payload = json.dumps(variants).replace("<", "\\u003c")
    buttons = "".join(
        f'<button type="button" data-loops="{mode}" aria-pressed="{str(mode == loops).lower()}" '
        f"{'disabled' if mode in unavailable or (wires == 'qubits' and mode != loops) else ''} "
        f'title="{html.escape(unavailable.get(mode, ""), quote=True)}">{label}</button>'
        for mode, label in (
            ("folded", "Fold loops"),
            ("body", "Open body"),
            ("expanded", "Expand iterations"),
        )
    )
    result = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{heading} — Qamomile</title>
<div id="{identifier}">
<style>
#{identifier}{{font:14px/1.5 system-ui,sans-serif;color:light-dark(#22343d,#e6eef1);background:light-dark(#fff,#172126);color-scheme:light dark;border:1px solid light-dark(#ccd9de,#40515b);border-radius:8px;overflow:hidden}}
#{identifier} header{{padding:14px 18px;border-bottom:1px solid light-dark(#ccd9de,#40515b);display:flex;align-items:center;gap:14px;flex-wrap:wrap}}
#{identifier} header strong{{overflow-wrap:anywhere;min-width:0;max-width:100%}}
#{identifier} button,#{identifier} select{{font:inherit;padding:6px 10px;border-radius:5px;border:1px solid light-dark(#ccd9de,#40515b);background:light-dark(#fff,#172126);color:inherit}}
#{identifier} button[aria-pressed=true]{{background:light-dark(#e8f2f5,#294652)}}
#{identifier} button:disabled{{opacity:.5}}
#{identifier} .diagram{{overflow:auto;max-height:none;background:#fff}}
#{identifier} .diagram>svg{{display:block}}
#{identifier} [data-value]{{cursor:pointer}}
#{identifier} .selected-port path,#{identifier} .selected-port circle{{stroke-width:3}}
#{identifier} .selected-port text{{font-weight:700;fill:#246b83}}
#{identifier} footer{{padding:10px 18px;font-size:12px}}
</style>
<header><strong>Qamomile · {heading}</strong>{buttons}
<label>Classical <select aria-label="Classical operations" {"disabled" if wires == "qubits" else ""}><option value="expressions" {"selected" if classical == "expressions" else ""}>Expressions</option><option value="expanded" {"selected" if classical == "expanded" else ""}>Dependencies</option></select></label><button type="button" data-zoom="fit">Fit</button><button type="button" data-zoom="1">100%</button></header>
<div class="diagram" tabindex="0" aria-label="Algorithm diagram; scroll horizontally to follow time">{variants[initial]}</div><footer aria-live="polite">{html.escape(footer)}</footer>
<script>(()=>{{
const root=document.getElementById("{identifier}"),views={payload};
let loops={json.dumps(loops)},zoom=1;
const select=root.querySelector('select'),diagram=root.querySelector('.diagram');
function resize(){{const svg=diagram.querySelector('svg');if(!svg)return;const box=svg.viewBox.baseVal;const scale=zoom==='fit'?Math.min(1,diagram.clientWidth/box.width):zoom;svg.style.width=box.width*scale+'px';svg.style.height=box.height*scale+'px';}}
function update(){{const key=loops+':'+select.value;if(views[key])diagram.innerHTML=views[key];root.querySelectorAll('[data-loops]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.loops===loops)));resize();}}
root.querySelectorAll('[data-loops]').forEach(b=>b.addEventListener('click',()=>{{loops=b.dataset.loops;update();}}));
root.querySelectorAll('[data-zoom]').forEach(b=>b.addEventListener('click',()=>{{zoom=b.dataset.zoom==='fit'?'fit':1;resize();}}));
select.addEventListener('change',update);
function highlight(event){{const port=event.target.closest('[data-value]');if(!port)return;root.querySelectorAll('[data-value]').forEach(item=>item.classList.toggle('selected-port',item.dataset.value===port.dataset.value||item.dataset.resultValue===port.dataset.value));root.querySelector('footer').textContent='v'+port.dataset.value+' · highlighted uses and result bindings within this view.';}}
diagram.addEventListener('click',highlight);
diagram.addEventListener('keydown',event=>{{if(event.key==='Enter'||event.key===' '){{if(event.target.closest('[data-value]')){{event.preventDefault();highlight(event);}}}}}});
new ResizeObserver(resize).observe(diagram);resize();
}})();</script>
</div></html>'''
    if len(result.encode()) > _MAX_HTML_BYTES:
        raise CapabilityError("Q7401: interactive diagram exceeds its output limit")
    return result
