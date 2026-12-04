"""Tests for measure_2 / reset_2 support.
"""

import os
import sys
import warnings

import pytest
from qiskit import transpile
from qiskit_ibm_runtime.fake_provider import FakeBoston, FakeKingston, FakeNighthawk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import circuits  # noqa: E402
import noise  # noqa: E402
import surfaceCode as sc  # noqa: E402

warnings.filterwarnings("ignore", message=".*not intended to represent.*")

ROUNDS = 2
D = 3
N_DATA = D * D
N_ANC = 8          # d=3 rotated code: 4 X + 4 Z stabilizers


@pytest.fixture(scope="module")
def surface():
    return sc.makeRotatedSC(D, ROUNDS, "0")


def _isa(qc, backend):
    return transpile(qc, backend, optimization_level=1, seed_transpiler=1)


def _ops(qc):
    return {k: v for k, v in qc.count_ops().items() if k.startswith(("measure", "reset"))}


# conversion (what goes to hardware)

def test_boston_converts_mid_circuit_only(surface):
    """Every round but the last uses measure_2; all resets become reset_2;
    the last round's syndromes and the final data readout stay plain measure."""
    b = FakeBoston()
    ops = _ops(circuits.useMidCircuitOps(b, _isa(surface, b)))
    assert ops["measure_2"] == N_ANC * (ROUNDS - 1)
    assert ops["measure"] == N_ANC + N_DATA
    assert ops["reset_2"] == N_ANC * ROUNDS
    assert "reset" not in ops


def test_kingston_converts_measures_but_keeps_resets(surface):
    b = FakeKingston()      # has measure_2 but no reset_2
    ops = _ops(circuits.useMidCircuitOps(b, _isa(surface, b)))
    assert ops["measure_2"] == N_ANC * (ROUNDS - 1)
    assert ops["reset"] == N_ANC * ROUNDS
    assert "reset_2" not in ops


def test_unsupported_backend_raises(surface):
    b = FakeNighthawk()     # no measure_2 in this snapshot
    with pytest.raises(ValueError, match="no measure_2"):
        circuits.useMidCircuitOps(b, _isa(surface, b))


def test_gates_and_bits_unchanged(surface):
    """Conversion only renames measure/reset; nothing else moves."""
    b = FakeBoston()
    t = _isa(surface, b)
    hw = circuits.useMidCircuitOps(b, t)
    other = lambda qc: {k: v for k, v in qc.count_ops().items()
                        if not k.startswith(("measure", "reset"))}
    assert other(hw) == other(t)
    assert hw.num_clbits == t.num_clbits
    assert sum(_ops(hw).values()) == sum(_ops(t).values())


def test_converted_circuit_is_isa():
    """Every instruction must be in the backend target, or Sampler rejects it."""
    b = FakeBoston()
    qc = circuits.makeRepetitionCode(3, numRounds=3)
    hw = circuits.useMidCircuitOps(b, _isa(qc, b))
    for inst in hw.data:
        name = inst.operation.name
        if name == "barrier":
            continue
        qargs = tuple(hw.find_bit(q).index for q in inst.qubits)
        assert b.target.instruction_supported(name, qargs), (name, qargs)
    assert hw.metadata == qc.metadata


# noise model (what we simulate)

def test_short_meas_preset_shortens_circuit(surface):
    b = FakeBoston()
    t = _isa(surface, b)
    normal = circuits.circuitDuration(t, b, noise.PRESETS["full"])
    short = circuits.circuitDuration(t, b, noise.PRESETS["full_short_meas"])
    assert short < normal


def test_durations_come_from_calibration():
    b = FakeBoston()
    q = 0
    durs = noise.instruction_durations(b, noise.PRESETS["full_short_meas"])
    expected = b.target["measure_2"][(q,)].duration
    assert durs.get("measure", [q], unit="s") == pytest.approx(expected, rel=1e-2)
    expected = b.target["reset_2"][(q,)].duration
    assert durs.get("reset", [q], unit="s") == pytest.approx(expected, rel=1e-2)


def test_manual_override_wins():
    b = FakeBoston()
    cfg = noise.NoiseConfig(mid_circuit_ops=True, measure_duration=1e-6)
    durs = noise.instruction_durations(b, cfg)
    assert durs.get("measure", [0], unit="s") == pytest.approx(1e-6, rel=1e-2)


def test_missing_instructions_warn_and_fall_back():
    b = FakeNighthawk()
    with pytest.warns(UserWarning, match="has no measure_2"):
        short = noise.instruction_durations(b, noise.PRESETS["full_short_meas"])
    normal = noise.instruction_durations(b, noise.PRESETS["full"])
    assert short.get("measure", [0]) == normal.get("measure", [0])
