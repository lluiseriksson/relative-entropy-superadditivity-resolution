"""Adversarial test suite and manuscript-to-verifier parity checks.

Run with: pytest -v -W error tests/test_suite.py
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_zero_float() -> dict:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "verify" / "verify_zero_float.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "AST_AUDIT=(0, 0, 0)" in proc.stdout
    assert "ZERO_FLOAT_ALL_PASS" in proc.stdout
    m = re.search(r"VERIFIED_CONSTANTS=(\{.*?\})\nZERO_FLOAT_ALL_PASS", proc.stdout, re.S)
    assert m is not None, "VERIFIED_CONSTANTS JSON block missing"
    return json.loads(m.group(1))


def test_zero_float_verifier_and_ast_audit():
    data = _run_zero_float()
    assert data["ast_audit"] == [0, 0, 0]
    assert data["bipartite_constants"]["2x2"] == "3/4"
    assert data["multipartite_constants"]["2x2x2"] == "7/12"
    assert data["two_qubit_witness"]["witness_2x2_arg"] == "4096/4375"
    assert data["pure_state_3x3_witness"]["pure_3x3_arg"] == "147604785831441/250000000000000"


def test_high_precision_check():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "verify" / "hp_check.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HP_ALL_PASS" in proc.stdout


@pytest.mark.parametrize(
    "dims",
    [(2, 2), (2, 3), (3, 3), (2, 4), (2, 2, 2), (2, 2, 3), (2, 3, 3), (2, 2, 2, 2)],
)
def test_adversarial_negative_control_general_constant(dims):
    """Any constant c = c(d_1,...,d_k) + delta (delta = 1e-3) is violated by sigma(eps)."""
    D = 1
    for d in dims:
        D *= d
    c_sharp = (1.0 - 1.0 / D) / sum(1.0 - 1.0 / d for d in dims)
    delta = 1e-3
    c_over = c_sharp + delta
    eps = 1e-250  # small enough that asymptotic ratio approaches c_sharp well within delta/10
    # Compute ratio analytically using exact log formula without float underflow in 1 - (D-1)eps
    log_inv_eps = -math.log(eps)
    s_joint = (1.0 - 1.0 / D) * log_inv_eps - math.log(D)
    s_margs = sum(
        (1.0 - 1.0 / d) * log_inv_eps - math.log(d) - (1.0 - 1.0 / d) * math.log(D / d)
        for d in dims
    )
    ratio = s_joint / s_margs
    assert ratio < c_over, f"Expected violation of c_sharp + {delta} for {dims}: got ratio={ratio}"
    assert ratio > c_sharp, f"Ratio must stay >= c_sharp for {dims}: got ratio={ratio}"


@pytest.mark.parametrize("r", [3, 4, 5, 6])
def test_adversarial_negative_control_pure_constant(r):
    """For r = min(m,n) >= 3, any constant c_pure(r) + 1e-3 is violated by |Phi_r^+> + sigma(eps)."""
    c_pure = r / (2.0 * (r - 1.0))
    c_over = c_pure + 1e-3
    # Evaluate exact asymptotic formula at eps = exp(-1e5) where O(eps) < 1e-40000
    log_inv_eps = 1e5
    s_max = log_inv_eps
    # On r x r: S_min(rho_A || sigma_A) = ((r-1)/r)*ln(1/eps) - ln(r) - ((r-1)/r)*ln(r) + O(eps)
    s_min_a = ((r - 1.0) / r) * log_inv_eps - math.log(r) - ((r - 1.0) / r) * math.log(r)
    ratio = s_max / (2.0 * s_min_a)
    assert ratio > c_pure, f"Ratio must stay >= c_pure({r}): got ratio={ratio}"
    assert ratio < c_over, f"Expected violation of c_pure({r}) + 1e-3: got ratio={ratio}"


@pytest.mark.parametrize("dims", [(2, 2), (2, 3), (2, 2, 2), (2, 2, 2, 2)])
def test_adversarial_negative_control_fixed_basis(dims):
    """Without unitaries, any constant 1/k + 1e-3 is violated by rho=|0..0><0..0| and sigma_fb(eps)."""
    k = len(dims)
    D = 1
    for d in dims:
        D *= d
    eps = 1e-6
    p0_joint = 0.5 * (1.0 - (D - 2) * eps)
    s_joint = -math.log(p0_joint)
    s_margs = 0.0
    for d in dims:
        p0_marg = p0_joint + (D // d - 1) * eps
        s_margs += -math.log(p0_marg)
    ratio = s_joint / s_margs
    assert ratio > 1.0 / k
    assert ratio < 1.0 / k + 1e-3


def test_pure_state_r2_positive_regime():
    """For min(m,n)=2, Conjecture (A) holds for pure states with excess >= 2 H(rho_A)."""
    for m, n in [(2, 2), (2, 3), (2, 4)]:
        for p1 in [1.0, 0.9, 0.75, 0.5]:
            p2 = 1.0 - p1
            h_p = 0.0
            for p in (p1, p2):
                if p > 0:
                    h_p -= p * math.log(p)
            # Test extreme anisotropic diagonal sigma_AB
            for eps in [1e-1, 1e-3, 1e-6]:
                mu_min = eps
                # Worst-case diagonal sigma: weight 1-(mn-1)eps on |00>, eps elsewhere
                a1 = 1.0 - (m - 1) * n * eps
                a2 = n * eps
                b1 = 1.0 - (n - 1) * m * eps
                b2 = m * eps
                s_max = -math.log(mu_min)
                s_min_a = -h_p - p1 * math.log(a1) - p2 * math.log(a2)
                s_min_b = -h_p - p1 * math.log(b1) - p2 * math.log(b2)
                delta = s_max - s_min_a - s_min_b
                assert delta >= 2.0 * h_p - 1e-11


def test_manuscript_digit_by_digit_parity():
    """Verify every certified numerical constant in paper/main.tex matches verify_zero_float.py."""
    data = _run_zero_float()
    tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")

    tw = data["two_qubit_witness"]
    p3 = data["pure_state_3x3_witness"]
    fb = data["fixed_basis_witness"]

    expected_tokens = [
        tw["witness_2x2_arg"].split("/")[0],
        tw["witness_2x2_arg"].split("/")[1],
        tw["witness_2x2_delta_nats_lo"],
        tw["witness_2x2_delta_nats_hi"],
        tw["witness_2x2_delta_bits_lo"],
        tw["witness_2x2_delta_bits_hi"],
        tw["eps_c_2x2_lo"],
        tw["eps_c_2x2_hi"],
        tw["kappa_c_2x2_lo"],
        tw["kappa_c_2x2_hi"],
        p3["pure_3x3_arg"].split("/")[0],
        p3["pure_3x3_arg"].split("/")[1],
        p3["pure_3x3_delta_nats_lo"],
        p3["pure_3x3_delta_nats_hi"],
        p3["pure_3x3_ratio_lo"],
        p3["pure_3x3_ratio_hi"],
        fb["2x2"]["ratio_lo"],
        fb["2x2"]["ratio_hi"],
        fb["2x2x2"]["ratio_lo"],
        fb["2x2x2"]["ratio_hi"],
    ]
    for tok in expected_tokens:
        assert tok in tex, f"Verified constant token {tok!r} missing from paper/main.tex"


def test_branding_prose_and_lean_hygiene():
    """Check canonical author spelling, zero em/en dashes in prose, and zero forbidden Lean tokens."""
    tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    assert "Lluis Eriksson" in tex
    assert "Lluís" not in tex
    assert "\\'i" not in tex
    assert "\u2014" not in tex
    assert "\u2013" not in tex
    assert "axiom-free" not in tex.lower()
    # Ensure no double-hyphens outside TikZ drawing commands and comments
    for lineno, line in enumerate(tex.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("%"):
            continue
        if any(k in line for k in ("\\draw", "\\fill", "rectangle", "plot")):
            continue
        assert "--" not in line, f"Double hyphen in prose at paper/main.tex:{lineno}: {line}"

    lean_src = (REPO_ROOT / "lean" / "SuperadditivityResolution.lean").read_text(encoding="utf-8")
    for forbidden in ("sorry", "admit", "native_decide", "axiom "):
        assert forbidden not in lean_src, f"Forbidden token {forbidden!r} in Lean source"
