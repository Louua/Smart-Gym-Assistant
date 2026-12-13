"""Smoke test: the documentation simulations (scripts/simulate.py) must keep running."""

import sys

import pytest

from scripts import simulate


@pytest.mark.parametrize("section", list(simulate.SECTIONS))
def test_simulation_section_runs(section, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["simulate", "--section", section])
    simulate.main()
    out = capsys.readouterr().out
    assert out.startswith("### Simulation")
    assert "|---|" in out


def test_squat_simulation_matches_documented_result(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["simulate", "--section", "squat"])
    simulate.main()
    out = capsys.readouterr().out
    assert "REJECTED: insufficient_depth" in out
    assert out.count("VALID REP") == 2
