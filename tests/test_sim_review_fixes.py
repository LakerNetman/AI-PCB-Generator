"""Negative regulators, case-only net names, transient start, built-in solver limits."""

from __future__ import annotations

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


def _R(ref, val="1meg"):
    return _C(ref, "resistor", val, "1", "2")


def _spec(comps, nets):
    return CircuitSpec(name="t", components=comps, nets=nets)


def _ngspice():
    eng = NgSpiceEngine()
    if not eng.find_ngspice():
        pytest.skip("ngspice not installed")
    return eng


def _lm7905(vin_net):
    # RIN gives the input net a second connection; RL loads the output.
    return _spec([_C("U1", "regulator", "LM7905", "GND", "VIN", "VOUT"), _R("RL", "1k"), _R("RIN")],
                 [_N("GND", ("U1", "1"), ("RL", "2"), ("RIN", "2")),
                  _N(vin_net, ("U1", "2"), ("RIN", "1")),
                  _N("-5V", ("U1", "3"), ("RL", "1"))])


def test_negative_regulator_outputs_its_voltage():
    eng = _ngspice()
    w = SpiceNetlistWriter(_lm7905("-12V"))
    res = eng.run(w.generate(AnalysisConfig()), AnalysisConfig())
    assert res.success
    out = [v for k, v in res.operating_point.node_voltages.items()
           if "5v" in k.lower() and "12" not in k]
    assert out and out[0] == pytest.approx(-5.0, abs=0.05)
    assert not any("dropout" in m for m in w.warnings)


def test_negative_regulator_dropout_still_detected():
    w = SpiceNetlistWriter(_lm7905("-6V"))
    w.generate(AnalysisConfig())
    assert any("dropout" in m for m in w.warnings)


def test_builtin_solver_rejects_transistors():
    spec = _spec([_C("Q1", "transistor", "2N2222", "B", "C", "E"), _R("R1", "1k"), _R("R2", "1k")],
                 [_N("5V", ("R1", "1"), ("R2", "1")), _N("C", ("R1", "2"), ("Q1", "2")),
                  _N("GND", ("Q1", "1"), ("Q1", "3"), ("R2", "2"))])
    res = PythonSolver().solve(SpiceNetlistWriter(spec).generate(AnalysisConfig()), AnalysisConfig())
    assert not res.success and "ngspice" in res.error_message


def test_builtin_solver_skips_subcircuit_bodies():
    netlist = "* t\nV1 a 0 DC 5\nR1 a 0 1k\n.subckt X inp out\nRout out 0 1e12\n.ends\n.op\n.end\n"
    res = PythonSolver().solve(netlist, AnalysisConfig())
    assert res.success
    assert "out" not in {k.lower() for k in res.operating_point.node_voltages}


def _rc():
    return _spec([_R("R1", "1k"), _C("C1", "capacitor", "1uF", "1", "2"), _R("R2")],
                 [_N("5V", ("R1", "1"), ("R2", "1")), _N("OUT", ("R1", "2"), ("C1", "1")),
                  _N("GND", ("C1", "2"), ("R2", "2"))])


def test_tran_card_uses_uic():
    text = SpiceNetlistWriter(_rc()).generate(AnalysisConfig(analysis_type="tran"))
    assert any(line.startswith(".tran") and line.rstrip().endswith("uic") for line in text.splitlines())


def test_rc_charging_curve_in_ngspice():
    eng = _ngspice()
    cfg = AnalysisConfig(analysis_type="tran", tran_step=1e-5, tran_stop=5e-3)
    res = eng.run(SpiceNetlistWriter(_rc()).generate(cfg), cfg)
    assert res.success
    out = next(v.values for k, v in res.signals.items() if "out" in k.lower())
    assert out[0] < 0.5 and out[-1] > 4.5


def test_case_only_net_names_get_distinct_nodes():
    eng = _ngspice()
    spec = _spec([_R("R1", "1k"), _R("R2", "1k"), _R("R3", "1k"), _R("R4", "1k")],
                 [_N("5V", ("R1", "1"), ("R4", "1")), _N("EN", ("R1", "2"), ("R2", "1")),
                  _N("GND", ("R2", "2"), ("R3", "2")), _N("En", ("R3", "1"), ("R4", "2"))])
    res = eng.run(SpiceNetlistWriter(spec).generate(AnalysisConfig()), AnalysisConfig())
    v = res.operating_point.node_voltages
    # EN: R1/R2 divider = 2.5 V; En: R4/R3 divider = 2.5 V, but a separate node.
    assert v["EN"] == pytest.approx(2.5, abs=0.01)
    assert len([k for k in v if k.lower().startswith("en")]) == 2  # two nodes, not one
