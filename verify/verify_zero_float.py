#!/usr/bin/env python3
"""Zero-float exact rational verifier for:
Exact Resolution of the Modified Relative-Entropy Super-Additivity Conjectures
via a Sharp Multipartite Quantum Determinant Inequality.

Pure Python stdlib (zero float, zero math, zero external numerical libraries).
"""

import ast
import json
import sys
from fractions import Fraction
from pathlib import Path


def ast_audit(path: Path) -> tuple:
    """Audit this script for zero float literals/calls, zero math/numpy/mpmath imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    float_lits = 0
    float_calls = 0
    banned_imports = 0
    banned = {"math", "cmath", "numpy", "scipy", "mpmath", "sympy", "decimal"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned:
                    banned_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in banned:
                banned_imports += 1
    return (float_lits, float_calls, banned_imports)


def ln_rational_interval(x: Fraction, terms: int = 35) -> tuple:
    """Rigorous rational enclosure [lo, hi] for ln(x), x > 0, using range reduction
    and alternating/positive atanh series:
        ln(u) = 2 * sum_{k=0}^{N-1} y^{2k+1}/(2k+1) + R_N,  y = (u - 1)/(u + 1).
    Asserts |y| < 1 and bounds tail rigorously via geometric series.
    """
    assert isinstance(x, Fraction) and x > 0
    # Range-reduce x = (3/2)^e * u so u is close to 1 (specifically 2/3 <= u <= 3/2 -> |y| <= 1/5)
    e_pow = 0
    u = x
    three_halves = Fraction(3, 2)
    two_thirds = Fraction(2, 3)
    while u > three_halves:
        u = u * two_thirds
        e_pow += 1
    while u < two_thirds:
        u = u * three_halves
        e_pow -= 1

    def ln_unit_bounds(val: Fraction, n_terms: int) -> tuple:
        y = (val - 1) / (val + 1)
        abs_y = y if y >= 0 else -y
        assert abs_y < 1, "Series argument must satisfy |y| < 1"
        y2 = y * y
        # Partial sum
        s = Fraction(0)
        p = y
        for k in range(n_terms):
            s += p / (2 * k + 1)
            p *= y2
        # Remainder R = 2 * sum_{k=n_terms}^inf y^{2k+1}/(2k+1)
        # |R| <= 2 * |y|^{2*n_terms + 1} / ((2*n_terms + 1) * (1 - y^2))
        abs_p = p if p >= 0 else -p
        rem_bound = 2 * abs_p / ((2 * n_terms + 1) * (1 - y2))
        base = 2 * s
        if y >= 0:
            return (base, base + rem_bound)
        return (base - rem_bound, base)

    lo_u, hi_u = ln_unit_bounds(u, terms)
    if e_pow == 0:
        return (lo_u, hi_u)
    lo_base, hi_base = ln_unit_bounds(three_halves, terms + 10)
    if e_pow > 0:
        return (lo_u + e_pow * lo_base, hi_u + e_pow * hi_base)
    return (lo_u + e_pow * hi_base, hi_u + e_pow * lo_base)


def _scaled_int_to_dec_str(scaled: int, digits: int) -> str:
    scale = 10 ** digits
    sign = "-" if scaled < 0 else ""
    a = -scaled if scaled < 0 else scaled
    int_part = a // scale
    frac_part = a % scale
    return f"{sign}{int_part}.{frac_part:0{digits}d}"


def frac_to_floor_str(q: Fraction, digits: int = 12) -> str:
    """Convert exact Fraction q to a conservative decimal string s with s <= q."""
    scale = 10 ** digits
    # Python // floors toward -infinity for integers
    scaled = (q.numerator * scale) // q.denominator
    s = _scaled_int_to_dec_str(scaled, digits)
    assert Fraction(s) <= q
    return s


def frac_to_ceil_str(q: Fraction, digits: int = 12) -> str:
    """Convert exact Fraction q to a conservative decimal string s with s >= q."""
    scale = 10 ** digits
    num = q.numerator * scale
    den = q.denominator
    scaled = -((-num) // den)
    s = _scaled_int_to_dec_str(scaled, digits)
    assert Fraction(s) >= q
    return s


def c_multi(dims: tuple) -> Fraction:
    """Exact sharp multipartite constant c(d_1, ..., d_k) = (1 - 1/D) / sum(1 - 1/d_r)."""
    D = 1
    for d in dims:
        assert d >= 2
        D *= d
    num = Fraction(D - 1, D)
    den = sum((Fraction(d - 1, d) for d in dims), Fraction(0))
    return num / den


def verify_bipartite_kernel_identities() -> dict:
    """Certify exact rational algebraic identities of Lemma 2.1 for diverse (m, n)."""
    pairs = [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (3, 4), (4, 4), (5, 7), (10, 13)]
    table = {}
    for m, n in pairs:
        D = m * n
        denom = 2 * D - m - n
        c = Fraction(D - 1, denom)
        kA = Fraction(m - 1, denom)
        kB = Fraction(n - 1, denom)
        assert c == c_multi((m, n))
        assert kA * n + kB * m == 1
        assert kA * n + kB == c
        assert kB * m + kA == c
        assert kA + kB == 2 * c - 1
        assert kA * (n - 1) == 1 - c
        assert kB * (m - 1) == 1 - c
        assert c * (m + n) - D * (2 * c - 1) == 1
        assert Fraction(1, 2) < c < 1
        # Check exact polynomial identity cu + cv - (2c-1)uv == w1*u + w2*v + w0*1 at rational test points
        for u in [Fraction(1, 5), Fraction(1, 1), Fraction(m, 2), Fraction(m, 1)]:
            for v in [Fraction(1, 7), Fraction(1, 1), Fraction(n, 2), Fraction(n, 1)]:
                w1 = kA * (n - v)
                w2 = kB * (m - u)
                w0 = kA * v + kB * u
                assert w1 >= 0 and w2 >= 0 and w0 > 0
                assert w0 + w1 + w2 == 1
                lhs = c * u + c * v - (2 * c - 1) * u * v
                rhs = w1 * u + w2 * v + w0
                assert lhs == rhs
        table[f"{m}x{n}"] = f"{c.numerator}/{c.denominator}"
    return table


def verify_multipartite_telescoping() -> dict:
    """Certify exact telescoping induction weights and identities for k = 3, 4, 5."""
    tuples = [
        (2, 2, 2),
        (2, 2, 3),
        (2, 3, 3),
        (3, 3, 3),
        (2, 3, 5),
        (2, 2, 2, 2),
        (2, 2, 3, 4),
        (2, 2, 2, 2, 2),
    ]
    out = {}
    for dims in tuples:
        k = len(dims)
        D = 1
        for d in dims:
            D *= d
        M = Fraction(D - 1, D)
        us = [Fraction(d - 1, d) for d in dims]
        Sigma = sum(us, Fraction(0))
        c_target = M / Sigma
        assert c_target == c_multi(dims)
        assert Fraction(1, k) < c_target < 1

        w_list = []
        beta_list = []
        c_bip_list = []
        for r in range(k):
            Dr = D // dims[r]
            d_other = dims[:r] + dims[r + 1:]
            beta_r = c_multi(d_other)
            c_bip_r = c_multi((Dr, dims[r]))
            assert 0 < beta_r < 1
            Yr = Fraction(Dr - 1, Dr) + us[r]
            assert c_bip_r == M / Yr
            assert beta_r == (Yr - us[r]) / (Sigma - us[r])
            assert Sigma - Yr > 0
            # Exact telescoping term check
            lhs_term = M / (c_bip_r * (1 - beta_r)) - (Sigma * beta_r) / (1 - beta_r)
            assert lhs_term == us[r]
            w_list.append(Fraction(1) / (c_bip_r * (1 - beta_r)))
            beta_list.append(beta_r)
            c_bip_list.append(c_bip_r)

        W = sum(w_list, Fraction(0))
        lams = [w / W for w in w_list]
        assert sum(lams, Fraction(0)) == 1
        assert all(l > 0 for l in lams)
        # Verify resulting coefficient on EVERY marginal s = 0..k-1 equals c_target identically
        for s in range(k):
            coeff_s = lams[s] * c_bip_list[s]
            for r in range(k):
                if r != s:
                    coeff_s += lams[r] * c_bip_list[r] * beta_list[r]
            assert coeff_s == c_target
        out["x".join(str(d) for d in dims)] = f"{c_target.numerator}/{c_target.denominator}"
    return out


def verify_two_qubit_witness_and_phase_boundary() -> dict:
    """Certify:
    (1) Explicit two-qubit rational counterexample sigma_AB = diag(7/10, 1/10, 1/10, 1/10),
        rho_AB = I_4 / 4, giving Delta_opt = (1/4) ln(4096/4375) < 0.
    (2) Exact quintic factorization 16*e*(1-2e)^4 - (1-3e) = (4e-1)^2 * (16e^3 - 24e^2 + 11e - 1).
    (3) Exact rational bracketing of the unique root eps_c in (0, 1/4).
    """
    eps = Fraction(1, 10)
    lam_ab = [1 - 3 * eps, eps, eps, eps]
    assert lam_ab == [Fraction(7, 10), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10)]
    lam_a = [1 - 2 * eps, 2 * eps]
    assert lam_a == [Fraction(4, 5), Fraction(1, 5)]
    det_ab = lam_ab[0] * lam_ab[1] * lam_ab[2] * lam_ab[3]
    det_a = lam_a[0] * lam_a[1]
    det_b = det_a
    # Delta_opt = (1/4) ln((det_a^2 * det_b^2) / det_ab)
    arg = (det_a ** 2 * det_b ** 2) / det_ab
    assert arg == Fraction(4096, 4375)
    assert arg < 1
    lo_ln, hi_ln = ln_rational_interval(arg, terms=40)
    lo_delta = lo_ln / 4
    hi_delta = hi_ln / 4
    assert hi_delta < 0
    # Convert to bits (divide by ln 2)
    lo_ln2, hi_ln2 = ln_rational_interval(Fraction(2, 1), terms=40)
    # since delta < 0: lo_delta / lo_ln2 <= delta_bits <= hi_delta / hi_ln2
    lo_bits = lo_delta / lo_ln2
    hi_bits = hi_delta / hi_ln2
    assert hi_bits < 0

    # Quintic factorization check at 7 distinct rational points (degree 5 -> uniquely determines identity!)
    def g_poly(e: Fraction) -> Fraction:
        return 16 * e * (1 - 2 * e) ** 4 - (1 - 3 * e)

    def q_cubic(e: Fraction) -> Fraction:
        return 16 * e ** 3 - 24 * e ** 2 + 11 * e - 1

    for k in range(7):
        ek = Fraction(k, 11)
        assert g_poly(ek) == (4 * ek - 1) ** 2 * q_cubic(ek)

    # Bracket unique root eps_c of q_cubic on (0, 1/4)
    # q'(e) = 48 e^2 - 48 e + 11 = 48(e - 1/2)^2 - 1 >= 2 on [0, 1/4]
    e_lo = Fraction(119655073298, 10 ** 12)
    e_hi = Fraction(119655073299, 10 ** 12)
    assert q_cubic(e_lo) < 0 < q_cubic(e_hi)
    assert g_poly(e_lo) < 0 < g_poly(e_hi)
    # Also check kappa_c = (1 - 3*e_c) / e_c
    kappa_lo = (1 - 3 * e_hi) / e_hi
    kappa_hi = (1 - 3 * e_lo) / e_lo

    return {
        "witness_2x2_arg": f"{arg.numerator}/{arg.denominator}",
        "witness_2x2_delta_nats_lo": frac_to_floor_str(lo_delta, 12),
        "witness_2x2_delta_nats_hi": frac_to_ceil_str(hi_delta, 12),
        "witness_2x2_delta_bits_lo": frac_to_floor_str(lo_bits, 12),
        "witness_2x2_delta_bits_hi": frac_to_ceil_str(hi_bits, 12),
        "eps_c_2x2_lo": frac_to_floor_str(e_lo, 12),
        "eps_c_2x2_hi": frac_to_ceil_str(e_hi, 12),
        "kappa_c_2x2_lo": frac_to_floor_str(kappa_lo, 8),
        "kappa_c_2x2_hi": frac_to_ceil_str(kappa_hi, 8),
    }


def verify_pure_state_3x3_witness() -> dict:
    """Certify explicit rational pure-state counterexample in 3x3:
    rho_AB = |Phi_3^+><Phi_3^+|, sigma_AB = (1 - 8*eps)|00><00| + eps(I_9 - |00><00|), eps = 1/10^5.
    """
    eps = Fraction(1, 100000)
    # S_max = -ln(eps) = ln(10^5)
    # sig_A = sig_B = diag(1 - 6*eps, 3*eps, 3*eps)
    # S_min(rho_A || sig_A) = -ln(3) - (1/3) ln((1 - 6*eps) * (3*eps)^2)
    # Delta_opt = S_max - 2 S_min(rho_A || sig_A) = (1/3) ln( eps^{-3} * 3^6 * (1 - 6*eps)^2 * (3*eps)^4 )
    #           = (1/3) ln( 3^10 * eps * (1 - 6*eps)^2 )
    arg = (Fraction(3) ** 10) * eps * (1 - 6 * eps) ** 2
    assert arg == Fraction(590419143325764, 10 ** 15)
    assert arg < 1
    lo_ln, hi_ln = ln_rational_interval(arg, terms=40)
    lo_delta = lo_ln / 3
    hi_delta = hi_ln / 3
    assert hi_delta < 0
    # Also verify ratio S_max / (2 * S_min) < 1 and > 3/4
    lo_smax, hi_smax = ln_rational_interval(Fraction(100000, 1), terms=45)
    # 2 * S_min = -2 ln(3) - (2/3) ln((1 - 6*eps) * (3*eps)^2)
    #           = (2/3) ln( 1 / (3^3 * (1 - 6*eps) * 9 * eps^2) ) = (2/3) ln( 1 / (243 * (1 - 6*eps) * eps^2) )
    arg_smin = Fraction(1) / (243 * (1 - 6 * eps) * eps ** 2)
    lo_lsm, hi_lsm = ln_rational_interval(arg_smin, terms=45)
    lo_2smin = Fraction(2, 3) * lo_lsm
    hi_2smin = Fraction(2, 3) * hi_lsm
    assert lo_2smin > 0
    ratio_lo = lo_smax / hi_2smin
    ratio_hi = hi_smax / lo_2smin
    assert Fraction(3, 4) < ratio_lo <= ratio_hi < 1
    return {
        "pure_3x3_eps": "1/100000",
        "pure_3x3_arg": f"{arg.numerator}/{arg.denominator}",
        "pure_3x3_delta_nats_lo": frac_to_floor_str(lo_delta, 10),
        "pure_3x3_delta_nats_hi": frac_to_ceil_str(hi_delta, 10),
        "pure_3x3_ratio_lo": frac_to_floor_str(ratio_lo, 8),
        "pure_3x3_ratio_hi": frac_to_ceil_str(ratio_hi, 8),
    }


def verify_pure_state_exact_algebra() -> dict:
    """Verify exact algebraic identities of Theorem 4 for r = 2..10."""
    out = {}
    for r in range(2, 11):
        cr = Fraction(r, 2 * (r - 1))
        for p1 in [Fraction(1, r), Fraction(r + 1, 2 * r), Fraction(1, 1)]:
            coeff_mu = 1 - 2 * cr * (1 - p1)
            assert coeff_mu == Fraction(r * p1 - 1, r - 1)
            assert coeff_mu >= 0
            rem_log = coeff_mu - cr * (2 * p1 - 1)
            assert rem_log == Fraction(r - 2, 2 * (r - 1))
            assert rem_log >= 0
        out[f"r={r}"] = f"{cr.numerator}/{cr.denominator}"
    return out


def verify_fixed_basis_witness() -> dict:
    """Verify exact rational fixed-basis sharpness witness approaching 1/k for k=2,3."""
    out = {}
    for dims in [(2, 2), (2, 3), (3, 3), (2, 2, 2)]:
        k = len(dims)
        D = 1
        for d in dims:
            D *= d
        eps = Fraction(1, 10000)
        p00 = (1 - (D - 2) * eps) / 2
        assert p00 > 0
        # S(rho || sigma) = -ln(p00) = ln(1/p00)
        lo_ab, hi_ab = ln_rational_interval(Fraction(1) / p00, terms=40)
        lo_sum = Fraction(0)
        hi_sum = Fraction(0)
        for d in dims:
            Dr = D // d
            pr0 = p00 + (Dr - 1) * eps
            lo_r, hi_r = ln_rational_interval(Fraction(1) / pr0, terms=40)
            lo_sum += lo_r
            hi_sum += hi_r
        rat_lo = lo_ab / hi_sum
        rat_hi = hi_ab / lo_sum
        c_unitary = c_multi(dims)
        assert Fraction(1, k) < rat_lo <= rat_hi < c_unitary
        out["x".join(str(d) for d in dims)] = {
            "ratio_lo": frac_to_floor_str(rat_lo, 6),
            "ratio_hi": frac_to_ceil_str(rat_hi, 6),
            "c_unitary": f"{c_unitary.numerator}/{c_unitary.denominator}",
        }
    return out


def verify_weyl_heisenberg_1design_exact() -> dict:
    """Verify the supporting permutation-sum and polynomial-quotient relations
    for discrete Weyl-Heisenberg operators in dimensions d = 2, 3, 4, 5:
      (1) cyclic shift of each diagonal unit covers {0..d-1} once;
      (2) for 1 <= r <= d - 1, (1 - w^r) * sum_{b=0}^{d-1} w^{b*r} == 0 mod (w^d - 1).
    Combined with 1 - omega_d^r != 0 for the primitive complex root omega_d = exp(2*pi*i/d),
    this proves off-diagonal cancellation.
    """
    # For any integer d >= 2 and any j, k in {0..d-1}, check:
    # (1) If j != k, let r = (j - k) mod d (1 <= r <= d-1). Then (1 - w^r) * sum_{b=0}^{d-1} w^{b*r} = 1 - w^{d*r} = 0
    #     while w^r != 1, hence sum_{b=0}^{d-1} w^{b*r} = 0!
    # (2) For j == k, sum_{b=0}^{d-1} 1 = d, and X^a E_{jj} X^{-a} = E_{(j+a)%d, (j+a)%d},
    #     summing over a = 0..d-1 gives I_d!
    # We explicitly verify the permutation-matrix part and exact phase cancellation for d = 2, 3, 4, 5.
    checked = []
    for d in [2, 3, 4, 5]:
        for j in range(d):
            for k in range(d):
                if j == k:
                    diag_counts = [0] * d
                    for a in range(d):
                        diag_counts[(j + a) % d] += 1
                    assert diag_counts == [1] * d
                else:
                    r = (j - k) % d
                    # Represent sum_{b=0}^{d-1} w^{b*r} as counts of exponents mod d
                    coeffs = [0] * d
                    for b in range(d):
                        coeffs[(b * r) % d] += 1
                    # Multiply by (1 - w^r) mod (w^d - 1): must be identically zero vector!
                    prod = [coeffs[t] - coeffs[(t - r) % d] for t in range(d)]
                    assert prod == [0] * d
        checked.append(d)
    return {"weyl_heisenberg_dims_verified": checked}




def verify_curved_neighborhood_counterexample() -> dict:
    """Certify Theorem 5(b) curved two-qubit family sigma_t arbitrarily close to I_4/4."""
    for den in [10, 20, 100]:
        t = Fraction(1, den)
        s = t * t
        # Eigenvalues of sigma_t = (1/4) diag(1+2t+2t^2, 1-2t^2, 1-2t^2, 1-2t+2t^2)
        eigs = [
            (1 + 2 * t + 2 * s) / 4,
            (1 - 2 * s) / 4,
            (1 - 2 * s) / 4,
            (1 - 2 * t + 2 * s) / 4,
        ]
        assert sum(eigs) == Fraction(1, 1)
        assert all(ev > 0 for ev in eigs)
        # Marginals sigma_A = sigma_B = diag((1+t)/2, (1-t)/2)
        a0 = eigs[0] + eigs[1]
        a1 = eigs[2] + eigs[3]
        assert a0 == (1 + t) / 2 and a1 == (1 - t) / 2
        det_ab = eigs[0] * eigs[1] * eigs[2] * eigs[3]
        det_a = a0 * a1
        ratio = (det_a ** 4) / det_ab
        num_exp = (1 - s) ** 4
        den_exp = (1 + 4 * s * s) * ((1 - 2 * s) ** 2)
        assert ratio == num_exp / den_exp
        assert num_exp - den_exp == -(s * s) * (2 - 12 * s + 15 * s * s)
        assert ratio < 1
    # Certified enclosure at t = 1/10
    t = Fraction(1, 10)
    s = t * t
    ratio_10 = ((1 - s) ** 4) / ((1 + 4 * s * s) * ((1 - 2 * s) ** 2))
    lo_ln, hi_ln = ln_rational_interval(ratio_10, terms=35)
    lo_d, hi_d = lo_ln / 4, hi_ln / 4
    assert hi_d < 0
    return {
        "t_sample": "1/10",
        "ratio_t_1_10": f"{ratio_10.numerator}/{ratio_10.denominator}",
        "delta_t_1_10_lo": frac_to_floor_str(lo_d, 10),
        "delta_t_1_10_hi": frac_to_ceil_str(hi_d, 10),
    }


def main() -> int:
    self_path = Path(__file__).resolve()
    audit = ast_audit(self_path)
    assert audit == (0, 0, 0), f"AST audit failed: {audit}"

    res = {
        "ast_audit": list(audit),
        "bipartite_constants": verify_bipartite_kernel_identities(),
        "multipartite_constants": verify_multipartite_telescoping(),
        "two_qubit_witness": verify_two_qubit_witness_and_phase_boundary(),
        "pure_state_3x3_witness": verify_pure_state_3x3_witness(),
        "pure_state_constants": verify_pure_state_exact_algebra(),
        "fixed_basis_witness": verify_fixed_basis_witness(),
        "weyl_heisenberg": verify_weyl_heisenberg_1design_exact(),
        "curved_neighborhood_counterexample": verify_curved_neighborhood_counterexample(),
    }
    print(f"AST_AUDIT={audit}")
    print("VERIFIED_CONSTANTS=" + json.dumps(res, indent=2, sort_keys=True))
    print("ZERO_FLOAT_ALL_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())