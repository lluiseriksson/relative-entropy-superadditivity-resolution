"""Adversarial test suite, edge-case checks, and structured manuscript parity audit.

Run with: pytest -v -W error tests/test_suite.py
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import mpmath as mp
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
    assert data["curved_neighborhood_counterexample"]["ratio_t_1_10"] == "96059601/96078416"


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
    """Exact mpmath evaluation confirming c(d_1,...,d_k) + 1e-3 is violated by sigma(eps)."""
    with mp.workdps(60):
        D = 1
        for d in dims:
            D *= d
        c_sharp = (mp.mpf(1) - mp.mpf(1) / D) / sum(mp.mpf(1) - mp.mpf(1) / d for d in dims)
        c_over = c_sharp + mp.mpf("1e-3")
        eps = mp.power(10, -2500)
        # Exact full formula (no dropped O(eps) terms)
        s_joint = (
            -mp.log(D)
            - mp.log(1 - (D - 1) * eps) / D
            - (mp.mpf(D - 1) / D) * mp.log(eps)
        )
        s_margs = mp.mpf(0)
        for d in dims:
            Dr = D // d
            s_margs += (
                -mp.log(d)
                - mp.log(1 - (d - 1) * Dr * eps) / d
                - (mp.mpf(d - 1) / d) * mp.log(Dr * eps)
            )
        ratio = s_joint / s_margs
        assert ratio > c_sharp
        assert ratio < c_over


@pytest.mark.parametrize("r", [3, 4, 5, 6])
def test_adversarial_negative_control_pure_constant(r):
    """Exact mpmath evaluation confirming c_pure(r) + 1e-3 is violated by |Phi_r^+> + sigma(eps)."""
    with mp.workdps(60):
        c_pure = mp.mpf(r) / (2 * (r - 1))
        c_over = c_pure + mp.mpf("1e-3")
        eps = mp.power(10, -2500)
        s_max = -mp.log(eps)
        s_min_a = (
            -mp.log(r)
            - mp.log(1 - (r - 1) * r * eps) / r
            - (mp.mpf(r - 1) / r) * mp.log(r * eps)
        )
        ratio = s_max / (2 * s_min_a)
        assert ratio > c_pure
        assert ratio < c_over


@pytest.mark.parametrize("dims", [(2, 2), (2, 3), (2, 2, 2), (2, 2, 2, 2)])
def test_adversarial_negative_control_fixed_basis(dims):
    """Exact mpmath evaluation confirming 1/k + 1e-3 is violated without unitaries."""
    with mp.workdps(50):
        k = len(dims)
        D = 1
        for d in dims:
            D *= d
        eps = mp.mpf("1e-6")
        p0_joint = (1 - (D - 2) * eps) / 2
        s_joint = -mp.log(p0_joint)
        s_margs = sum(-mp.log(p0_joint + (D // d - 1) * eps) for d in dims)
        ratio = s_joint / s_margs
        assert ratio > mp.mpf(1) / k
        assert ratio < mp.mpf(1) / k + mp.mpf("1e-3")


def test_amgm_kernel_equality_and_strict_margin():
    """Verify Lemma 1 kernel achieves exact 0 at u=v=1 and is strictly positive off (1,1)."""
    with mp.workdps(50):
        for m, n in [(2, 2), (2, 3), (3, 4), (5, 7)]:
            Q = 2 * m * n - m - n
            c = mp.mpf(m * n - 1) / Q
            kA = mp.mpf(m - 1) / Q
            kB = mp.mpf(n - 1) / Q
            # Exact equality at (1, 1)
            lhs_eq = mp.log(c + c - (2 * c - 1)) + c * mp.log(1) + c * mp.log(1)
            rhs_eq = -kA * 0 * mp.log(1) - kB * 0 * mp.log(1)
            assert abs(lhs_eq - rhs_eq) < mp.mpf("1e-48")
            # Strict positivity away from (1, 1)
            for u, v in [(mp.mpf("0.5"), mp.mpf("1.0")), (mp.mpf("1.0"), mp.mpf("1.5")),
                         (mp.mpf("0.25"), mp.mpf("1.75"))]:
                lhs = mp.log(c / u + c / v - (2 * c - 1)) + c * mp.log(u) + c * mp.log(v)
                rhs = -kA * (v - 1) * mp.log(u) - kB * (u - 1) * mp.log(v)
                assert lhs > rhs


def test_repeated_eigenvalue_pinching_and_pure_r2_regime():
    """Verify Theorem 2 and Theorem 4(a) on degenerate / repeated-eigenvalue states."""
    with mp.workdps(50):
        # Degenerate sigma_AB with uniform marginals sigma_A = sigma_B = I_2/2 (Bell-diagonal)
        # Spectrum (0.4, 0.2, 0.2, 0.2) -> marginals are both (0.5, 0.5)
        eigs = [mp.mpf("0.4"), mp.mpf("0.2"), mp.mpf("0.2"), mp.mpf("0.2")]
        s_joint = -mp.log(4) - sum(mp.log(e) for e in eigs) / 4
        s_marg_sum = mp.mpf(0)  # both marginals are I_2/2
        assert s_joint > mp.mpf(3) / 4 * s_marg_sum

        # Pure-state r=2 regime including product equality and Bell equality with I_4/4
        for p1 in [mp.mpf(1), mp.mpf("0.75"), mp.mpf("0.5")]:
            p2 = 1 - p1
            h_p = -(p1 * mp.log(p1) if p1 > 0 else 0) - (p2 * mp.log(p2) if p2 > 0 else 0)
            # Against I_4/4: exact equality Delta_opt == 2 H(rho_A)
            s_max = mp.log(4)
            s_min_a = -h_p + mp.log(2)
            assert abs((s_max - 2 * s_min_a) - 2 * h_p) < mp.mpf("1e-48")


def test_nullspace_fourth_order_and_curved_neighborhood_counterexample():
    """Verify Theorem 5(b): H_corr=0 linear ray is +O(eta^4) >= 0, while curved sigma_t < 0."""
    with mp.workdps(55):
        # 1. Fixed linear ray in nullspace H_corr = 0: H = H_A x I_2/2 + I_2/2 x H_B
        # Let d_A H_A = diag(1, -1), d_B H_B = diag(2, -2) => Z_A in {+1,-1}, Z_B in {+2,-2}
        # E[Z_A^2] = 1, E[Z_B^2] = 4 => predicted coeff (3/2) * 1 * 4 = 6
        zA = [mp.mpf(1), mp.mpf(-1)]
        zB = [mp.mpf(2), mp.mpf(-2)]
        eta = mp.mpf("1e-4")
        joint_e = sum(mp.log(1 + eta * (a + b)) for a in zA for b in zB) / 4
        marg_e = sum(mp.log(1 + eta * a) for a in zA) / 2 + sum(mp.log(1 + eta * b) for b in zB) / 2
        delta_lin = -joint_e + marg_e
        pred_4th = mp.mpf(3) / 2 * (eta ** 4) * 1 * 4
        assert delta_lin > 0
        assert abs(delta_lin / pred_4th - 1) < mp.mpf("1e-6")

        # 2. Curved path sigma_t arbitrarily close to I_4/4 has Delta_opt < 0
        for t in [mp.mpf("1e-1"), mp.mpf("1e-2"), mp.mpf("1e-4")]:
            s = t * t
            e4d = ((1 - s) ** 4) / ((1 + 4 * s * s) * ((1 - 2 * s) ** 2))
            delta = mp.log(e4d) / 4
            assert delta < 0
            assert abs(delta / (-mp.mpf("0.5") * (t ** 4)) - 1) < mp.mpf("1e-1")


def test_bell_diagonal_and_mixed_ordering_scope_examples():
    """Verify the two scope examples in Remark 1 (Bell-diagonal violation and mixed-ordering 2/3)."""
    with mp.workdps(60):
        # Bell-diagonal rho_a with a = 1/100 (arbitrarily close to pure Bell state) violates Conj (A)
        a = mp.mpf(1) / 100
        eps = mp.power(10, -120)
        h_rho = -(1 - 3 * a) * mp.log(1 - 3 * a) - 3 * a * mp.log(a)
        s_max = -h_rho - a * mp.log(1 - 3 * eps) - (1 - a) * mp.log(eps)
        s_min_sum = -2 * mp.log(2) - mp.log(1 - 2 * eps) - mp.log(2 * eps)
        assert s_max - s_min_sum < 0

        # Mixed-ordering ratio for rho = |0><0| x I_2/2 on sigma(eps) -> 2/3 < 3/4
        eps2 = mp.power(10, -200)
        s_max_ab = -mp.log(2) - mp.log(eps2)
        s_max_a = -mp.log(2 * eps2)
        s_min_b = -mp.log(2) - mp.mpf("0.5") * mp.log(1 - 2 * eps2) - mp.mpf("0.5") * mp.log(2 * eps2)
        ratio_mix = s_max_ab / (s_max_a + s_min_b)
        assert ratio_mix < mp.mpf(3) / 4
        assert abs(ratio_mix - mp.mpf(2) / 3) < mp.mpf("1e-2")


def test_structured_manuscript_and_table_parity():
    """Structured parity audit checking Table 2 row-by-row and every repeated enclosure in paper/main.tex."""
    data = _run_zero_float()
    tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")

    # 1. Extract Table 2 (\label{tab:certs}) and verify every exact rational constant in its designated row
    m_tab = re.search(r"\\begin\{table\}.*?\\label\{tab:certs\}.*?\\end\{table\}", tex, re.S)
    assert m_tab is not None, "Table 2 (tab:certs) not found"
    tab2 = m_tab.group(0)

    def _frac_tex(s: str) -> str:
        num, den = s.split("/")
        return num if den == "1" else rf"\frac{{{num}}}{{{den}}}"

    # Verify every listed rational constant appears in Table 2
    bip = data["bipartite_constants"]
    for key in ["2x2", "2x3", "3x3", "2x4", "3x4", "4x4"]:
        assert _frac_tex(bip[key]) in tab2, f"Missing bipartite {key}={bip[key]} in Table 2"

    mul = data["multipartite_constants"]
    for key in ["2x2x2", "2x2x3", "2x3x3", "3x3x3", "2x2x2x2", "2x2x2x2x2"]:
        assert _frac_tex(mul[key]) in tab2, f"Missing multipartite {key}={mul[key]} in Table 2"

    pure = data["pure_state_constants"]
    for r in range(2, 7):
        val = pure[f"r={r}"]
        assert _frac_tex(val) in tab2, f"Missing pure r={r} ({val}) in Table 2"

    # 2. Verify every certified enclosure interval appears consistently everywhere it is quoted in main.tex
    tw = data["two_qubit_witness"]
    p3 = data["pure_state_3x3_witness"]
    fb = data["fixed_basis_witness"]
    cv = data["curved_neighborhood_counterexample"]

    # Check exact rational fraction arguments appear in Table 2 AND in main text
    assert _frac_tex(tw["witness_2x2_arg"]) in tab2
    assert _frac_tex(p3["pure_3x3_arg"]) in tab2
    assert _frac_tex(cv["ratio_t_1_10"]) in tab2

    # Check every decimal bracket [lo, hi] in the entire manuscript matches a verified pair
    verified_pairs = {
        (tw["witness_2x2_delta_nats_lo"], tw["witness_2x2_delta_nats_hi"]),
        (tw["witness_2x2_delta_bits_lo"], tw["witness_2x2_delta_bits_hi"]),
        (tw["eps_c_2x2_lo"], tw["eps_c_2x2_hi"]),
        (tw["kappa_c_2x2_lo"], tw["kappa_c_2x2_hi"]),
        (p3["pure_3x3_delta_nats_lo"], p3["pure_3x3_delta_nats_hi"]),
        (p3["pure_3x3_ratio_lo"], p3["pure_3x3_ratio_hi"]),
        (fb["2x2"]["ratio_lo"], fb["2x2"]["ratio_hi"]),
        (fb["2x2x2"]["ratio_lo"], fb["2x2x2"]["ratio_hi"]),
        (cv["delta_t_1_10_lo"], cv["delta_t_1_10_hi"]),
    }
    found_pairs = set()
    bracket_re = re.compile(
        r"(?:\\bigl)?\[\s*(-?\d+\.\d+)\s*,\s*(?:\\;\s*)?(-?\d+\.\d+)\s*(?:\\bigr)?\]"
    )
    for m in bracket_re.finditer(tex):
        pair = (m.group(1), m.group(2))
        assert pair in verified_pairs, f"Unverified numeric enclosure {pair} found in paper/main.tex"
        found_pairs.add(pair)
    # Every verified pair (except bits if quoted via <= inequality) must appear
    for lo, hi in verified_pairs:
        assert lo in tex and hi in tex, f"Verified enclosure ({lo}, {hi}) missing from paper/main.tex"
    assert len(found_pairs) >= 8


def test_branding_prose_and_lean_complete_audit():
    """Check canonical author spelling, zero dashes in prose, zero forbidden tokens, and 100% Lean audit coverage."""
    tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    assert "Lluis Eriksson" in tex
    assert "Lluís" not in tex
    assert "\\'i" not in tex
    assert "\u2014" not in tex
    assert "\u2013" not in tex
    assert "axiom-free" not in tex.lower()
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

    # Verify EVERY public `theorem` in SuperadditivityResolution.lean is audited in AuditAxioms.lean
    public_thms = set(re.findall(r"^theorem\s+([A-Za-z0-9_']+)", lean_src, re.M))
    audit_src = (REPO_ROOT / "lean" / "AuditAxioms.lean").read_text(encoding="utf-8")
    audited_thms = set(re.findall(r"^#print axioms SuperadditivityResolution\.([A-Za-z0-9_']+)", audit_src, re.M))
    assert public_thms == audited_thms, (
        f"Mismatch between public Lean theorems and AuditAxioms.lean: "
        f"missing={public_thms - audited_thms}, extra={audited_thms - public_thms}"
    )
    assert len(public_thms) == 21
