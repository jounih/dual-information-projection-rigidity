"""Regression tests for Probe 1698: Information Projection Dominos (Dominos 1-6)."""

from __future__ import annotations

import importlib.util
import pathlib


def _load_probe_1698():
    path = pathlib.Path(__file__).resolve().parents[1] / "analysis" / "1698_information_projection_dominos_verify.py"
    spec = importlib.util.spec_from_file_location("probe_1698", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_probe_1698_all_six_information_projection_dominos() -> None:
    mod = _load_probe_1698()

    r1 = mod.verify_domino1_dual_projection_rigidity()
    assert int(r1["cases_tested"]) == 10
    assert r1["max_richardson_err"] < 1e-9

    r2 = mod.verify_domino2_quantum_umegaki_and_bargmann()
    assert r2["max_pyth_m"] < 1e-13
    assert r2["max_pyth_i"] < 1e-13
    assert r2["bargmann_coherence_floor"] > 0.2

    r3 = mod.verify_domino3_woodbury_i_projection()
    assert r3["ood_grad_ratio"] > 100.0
    assert r3["pythagorean_residual"] < 1e-11

    r4 = mod.verify_domino4_bregman_voronoi()
    assert r4["is_purity"] > 0.95
    assert r4["is_purity"] > r4["cos_purity"] + 0.5

    r5 = mod.verify_domino5_bregman_withdrawal()
    assert r5["max_kl_withdrawal"] < 1e-12
    assert r5["cross_paired_defect_kl"] > 1e-3

    r6 = mod.verify_domino6_rule54_phase_diagram()
    assert int(r6["k1_wins_at_pi_over_2"]) == 0
    assert int(r6["k1_wins_at_theta_0"]) > 300
    assert r6["tie_err_at_theta_crit"] < 1e-14
