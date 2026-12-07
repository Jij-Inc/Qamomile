"""QSVT decode types follow the problem type and allow zero successes."""

from typing import assert_type

import ommx.v1

import qamomile as qm
from qamomile.optimization import (
    BinaryModel,
    DecodedSamples,
    QSVTEigenstateFilterConverter,
)
from qamomile.stdlib import QSVTPhases


def _check_filter_types(instance: ommx.v1.Instance, record: qm.RunRecord) -> None:
    """Check both input forms against the same measurement record."""
    model = BinaryModel.from_hubo({(7,): 2.0}, constant=-0.5)
    conv = QSVTEigenstateFilterConverter(model)
    phases = QSVTPhases.from_qsp_wx((0.0, 0.0))
    assert_type(conv.program(mu=0.75, phases=phases), qm.Program)
    assert_type(conv.decode(record), DecodedSamples | None)
    assert_type(
        QSVTEigenstateFilterConverter(model.to_ising()).decode(record),
        DecodedSamples | None,
    )
    assert_type(
        QSVTEigenstateFilterConverter(instance).decode(record), ommx.v1.SampleSet | None
    )
