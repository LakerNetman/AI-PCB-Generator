"""Adjustable regulators, aborted ngspice runs, built-in transient time axis."""

import numpy as np
import pytest

from src.ai.schemas import CircuitSpec
from src.simulation.engine import NgSpiceEngine
from src.simulation.netlist_writer import SpiceNetlistWriter
from src.simulation.python_solver import PythonSolver
from src.simulation.results import AnalysisConfig


def _C(ref, cat, val, *pins):
    return {"ref": ref, "category": cat, "value": val,
            "pins": [{"number": str(i + 1), "name": p} for i, p in enumerate(pins)]}


def _N(name, *c):
    return {"name": name, "connections": [{"ref": r, "pin": p} for r, p in c]}


# R2-3 — adjustable regulators
def test_lm317_divider_sets_output():
    eng = NgSpiceEngine()
    if not eng.find_ngspice():
        pytest.skip("ngspice not installed")
    spec = CircuitSpec(name="t", components=[
        _C("U1", "regulator", "LM317", "ADJ", "VOUT", "VIN"),
        _C("R1", "resistor", "240", "1", "2"), _C("R2", "resistor", "720", "1", "2"),
        _C("RIN", "resistor", "1meg", "1", "2")],
        nets=[_N("ADJ", ("U1", "1"), ("R1", "2"), ("R2", "1")), _N("VOUT", ("U1", "2"), ("R1", "1")),
              _N("12V", ("U1", "3"), ("RIN", "1")), _N("GND", ("R2", "2"), ("RIN", "2"))])
    res = eng.run(SpiceNetlistWriter(spec).generate(AnalysisConfig()), AnalysisConfig())
    v = res.operating_point.node_voltages
    assert v["VOUT"] == pytest.approx(5.0, abs=0.01)
    assert v["ADJ"] == pytest.approx(3.75, abs=0.01)


# R2-9 — a non-zero ngspice exit is a failure even with a raw file
def test_nonzero_exit_is_failure(tmp_path, monkeypatch):
    eng = NgSpiceEngine()
    if not eng.find_ngspice():
        pytest.skip("ngspice not installed")
    import subprocess
    real_run = subprocess.run

    def fake_run(cmd, **kw):
        proc = real_run(cmd, **kw)
        return subprocess.CompletedProcess(cmd, 1, proc.stdout,
                                           proc.stderr + "\nError: timestep too small")
    monkeypatch.setattr("src.simulation.engine.subprocess.run", fake_run)
    res = eng.run("* t\nV1 a 0 DC 5\nR1 a 0 1k\n.op\n.end\n", AnalysisConfig())
    assert not res.success and "timestep too small" in res.error_message


# R2-12 — built-in transient time axis
def test_builtin_tran_time_axis_and_start():
    cfg = AnalysisConfig(analysis_type="tran", tran_step=0.3e-3, tran_stop=1e-3)
    res = PythonSolver().solve("* t\nV1 a 0 DC 5\nR1 a b 1k\nC1 b 0 1u\n.end\n", cfg)
    assert res.success
    t = res.x_axis.values if res.x_axis is not None else None
    v = res.signals["v(b)"].values
    assert t[0] == 0 and t[-1] == pytest.approx(1e-3)
    assert np.allclose(np.diff(t), t[1] - t[0])
    assert v[0] < 0.05  # capacitor discharged at power-on
    tau = 1e-3
    assert v[-1] == pytest.approx(5 * (1 - np.exp(-1e-3 / tau)), rel=0.15)


def test_builtin_tran_start_time_skips_but_still_integrates():
    cfg = AnalysisConfig(analysis_type="tran", tran_step=1e-5, tran_stop=5e-3, tran_start=4e-3)
    res = PythonSolver().solve("* t\nV1 a 0 DC 5\nR1 a b 1k\nC1 b 0 1u\n.end\n", cfg)
    t = res.x_axis.values
    assert t[0] >= 4e-3 - 1e-9 and res.signals["v(b)"].values[0] > 4.5
