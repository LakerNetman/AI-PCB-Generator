"""Footprint pinout/size defaults and routed-net detection."""

from __future__ import annotations

import pytest

from src.pcb import footprints
from src.pcb.generator import Board, Pad, PlacedComponent, TraceSegment


def _pads(name, n):
    return {p.number: p for p in footprints.lookup(name, "", n)}

# R1-1 — SOT-23 pin 1 top-left, pin 2 bottom-left (KiCad, Y-down)
def test_sot23_matches_kicad_pinout():
    p = _pads("SOT-23", 3)
    assert (p["1"].x_mm, p["1"].y_mm) == (-0.9375, -0.95)
    assert (p["2"].x_mm, p["2"].y_mm) == (-0.9375, 0.95)
    assert p["3"].x_mm > 0 and p["3"].y_mm == 0


# R1-2 — a net with copper but an open pad is still unrouted
def _three_pad_board(traces):
    pads = [Pad(net_name="N", x_mm=i * 5.0, number="1", component_ref=f"R{i}") for i in range(3)]
    return Board(components=[PlacedComponent(ref=p.component_ref, pads=[p]) for p in pads],
                 traces=traces)


def test_partly_routed_net_is_unrouted():
    b = _three_pad_board([TraceSegment("N", 0, 0, 5, 0),
                          TraceSegment("N", 5, 0, 10, 0, is_ratsnest=True)])
    assert b.unrouted_nets() == ["N"]


def test_fully_routed_net_is_routed():
    b = _three_pad_board([TraceSegment("N", 0, 0, 5, 0), TraceSegment("N", 5, 0, 10, 0)])
    assert b.unrouted_nets() == []


# R1-4 — QFP needs a known body/pitch; no overlapping corner pads
@pytest.mark.parametrize("name,n,pitch", [("TQFP-44", 44, 0.8), ("LQFP-64", 64, 0.5),
                                           ("TQFP-100", 100, 0.5), ("LQFP-48", 48, 0.5)])
def test_qfp_standard_sizes(name, n, pitch):
    pads = footprints.lookup(name, "", n)
    assert pads and len(pads) == n
    assert abs(abs(pads[1].y_mm - pads[0].y_mm) - pitch) < 1e-9
    assert not footprints._quad_corners_overlap(pads, n)


def test_unknown_qfp_size_is_not_invented():
    assert not footprints.lookup("QFP-52", "", 52)
    assert footprints.lookup("LQFP-64_10x10mm_P0.5mm", "", 64)


# R1-5 — DIP/SOIC row defaults
def test_dip_row_defaults():
    span = lambda name, n: round(max(p.x_mm for p in footprints.lookup(name, "", n))
                                 - min(p.x_mm for p in footprints.lookup(name, "", n)), 2)
    assert span("DIP-28", 28) == 7.62
    assert span("DIP-24", 24) == 7.62
    assert span("DIP-40", 40) == 15.24
    assert span("DIP-28_W15.24mm", 28) == 15.24


def test_soic_wide_default_from_20_pins():
    xmax = lambda name, n: max(p.x_mm for p in footprints.lookup(name, "", n))
    assert xmax("SOIC-8", 8) == 2.475
    assert xmax("SOIC-16", 16) == 2.475
    assert xmax("SOIC-28", 28) == 4.65
    assert xmax("SOIC-20_7.5x12.8mm", 20) == 4.65
