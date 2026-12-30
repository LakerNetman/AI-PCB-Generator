"""KiCad output escapes quotes in values, footprints and net names."""

from src.pcb.exporter import export_kicad_pcb
from src.pcb.generator import Board, BoardOutline, Pad, PlacedComponent


# R1-7 — quotes in KiCad strings
def test_kicad_output_escapes_quotes(tmp_path):
    b = Board(outline=BoardOutline(width_mm=20, height_mm=20), components=[PlacedComponent(
        ref="U1", value='OLED 0.96"', footprint='x"y',
        pads=[Pad(number="1", net_name='N"1', x_mm=5, y_mm=5)])])
    text = export_kicad_pcb(b, tmp_path / "t.kicad_pcb").read_text()
    assert '"OLED 0.96\\""' in text and '"N\\"1"' in text
    # every line has balanced unescaped quotes
    for line in text.splitlines():
        assert line.replace('\\"', "").count('"') % 2 == 0, line
