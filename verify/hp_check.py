#!/usr/bin/env python3
"""50-digit high-precision mpmath verifier (Layer 2) for:
Exact Resolution of the Modified Relative-Entropy Super-Additivity Conjectures
via a Sharp Multipartite Quantum Determinant Inequality.
"""

import mpmath as mp

mp.mp.dps = 55


def mpf_c(dims):
    D = 1
    for d in dims:
        D *= d
    return (mp.mpf(D - 1) / D) / sum(mp.mpf(d - 1) / d for d in dims)


def mp_eigh_vals(M):
    """Eigenvalues of Hermitian matrix M as sorted list of mp.mpf (ascending)."""
    vals, _ = mp.eigh(M)
    return sorted([mp.re(v) for v in vals])


def mp_ptrace(M, dims, keep):
    """Partial trace of M (D x D mp.matrix) keeping subsystem index `keep`."""
    k = len(dims)
    D = 1
    for d in dims:
        D *= d
    dk = dims[keep]
    # Strides
    strides = [1] * k
    for i in range(k - 2, -1, -1):
        strides[i] = strides[i + 1] * dims[i + 1]
    res = mp.zeros(dk, dk)
    # Iterate over all multi-indices of other subsystems
    other_dims = [dims[i] for i in range(k) if i != keep]
    other_strides = [strides[i] for i in range(k) if i != keep]
    n_other = D // dk
    for idx in range(n_other):
        tmp = idx
        base = 0
        for od, os in zip(reversed(other_dims), reversed(other_strides)):
            digit = tmp % od
            tmp //= od
            base += digit * os
        for a in range(dk):
            ra = base + a * strides[keep]
            for b in range(dk):
                cb = base + b * strides[keep]
                res[a, b] += M[ra, cb]
    return res


def mp_S_rel(rho, sig):
    """Exact 50-digit quantum relative entropy Tr(rho (ln rho - ln sig))."""
    d = rho.rows
    wr, vr = mp.eigh(rho)
    ws, vs = mp.eigh(sig)
    # log sig
    log_sig = mp.zeros(d, d)
    for j in range(d):
        lj = mp.log(mp.re(ws[j]))
        for a in range(d):
            for b in range(d):
                log_sig[a, b] += lj * vs[a, j] * mp.conj(vs[b, j])
    # -H(rho) = sum lam ln lam
    neg_H = mp.mpf(0)
    for j in range(d):
        wj = mp.re(wr[j])
        if wj > mp.mpf("1e-45"):
            neg_H += wj * mp.log(wj)
    tr_term = mp.mpf(0)
    for a in range(d):
        for b in range(d):
            tr_term += rho[a, b] * log_sig[b, a]
    return mp.re(neg_H - tr_term)


def mp_H_vn(M):
    ws = mp_eigh_vals(M)
    return -sum(w * mp.log(w) for w in ws if w > mp.mpf("1e-45"))


def mp_H_kl(p_desc, q_ord):
    s = mp.mpf(0)
    for pi, qi in zip(p_desc, q_ord):
        if pi > mp.mpf("1e-45"):
            s += pi * (mp.log(pi) - mp.log(qi))
    return s


def check_witnesses_50dps():
    # 1. Two-qubit witness
    delta_nats = mp.log(mp.mpf(4096) / 4375) / 4
    delta_bits = delta_nats / mp.log(2)
    assert delta_nats < 0
    assert mp.nstr(delta_nats, 12).startswith("-0.01647390801")
    assert mp.nstr(delta_bits, 12).startswith("-0.02376682540")
    print("2x2 witness (nats, 50d):", mp.nstr(delta_nats, 50))
    print("2x2 witness (bits, 50d):", mp.nstr(delta_bits, 50))

    # 2. Unique critical root eps_c(2,2) of 16 e^3 - 24 e^2 + 11 e - 1 = 0
    q = lambda e: 16 * e**3 - 24 * e**2 + 11 * e - 1
    ec = mp.findroot(q, mp.mpf("0.119655"))
    assert abs(q(ec)) < mp.mpf("1e-50")
    g = lambda e: 16 * e * (1 - 2 * e)**4 - (1 - 3 * e)
    assert abs(g(ec)) < mp.mpf("1e-50")
    kc = (1 - 3 * ec) / ec
    print("eps_c(2,2) (50d):      ", mp.nstr(ec, 50))
    print("kappa_c(2,2) (50d):    ", mp.nstr(kc, 50))

    # 3. Pure 3x3 witness at eps = 10^-5
    eps = mp.mpf(1) / 100000
    arg_p3 = (mp.mpf(3)**10) * eps * (1 - 6 * eps)**2
    d_p3 = mp.log(arg_p3) / 3
    assert d_p3 < 0
    s_max = mp.log(1 / eps)
    s_min_a = -mp.log(3) - (mp.log(1 - 6 * eps) + 2 * mp.log(3 * eps)) / 3
    assert abs(d_p3 - (s_max - 2 * s_min_a)) < mp.mpf("1e-48")
    rat_p3 = s_max / (2 * s_min_a)
    assert mp.mpf(3) / 4 < rat_p3 < 1
    print("Pure 3x3 delta (50d):  ", mp.nstr(d_p3, 50))
    print("Pure 3x3 ratio (50d):  ", mp.nstr(rat_p3, 50))


def check_pointwise_kernel_50dps():
    for m, n in [(2, 2), (2, 3), (3, 3), (4, 5)]:
        c = mpf_c((m, n))
        denom = mp.mpf(2 * m * n - m - n)
        kA = mp.mpf(m - 1) / denom
        kB = mp.mpf(n - 1) / denom
        for u_num in [1, 3, 7, 10 * m - 1]:
            u = mp.mpf(u_num) / 10
            if u > m:
                continue
            for v_num in [1, 4, 9, 10 * n - 1]:
                v = mp.mpf(v_num) / 10
                if v > n:
                    continue
                lhs = mp.log(c * u + c * v - (2 * c - 1) * u * v)
                rhs = kA * (n - v) * mp.log(u) + kB * (m - u) * mp.log(v)
                assert lhs >= rhs - mp.mpf("1e-50")
                if abs(u - 1) > mp.mpf("1e-20") or abs(v - 1) > mp.mpf("1e-20"):
                    if u < m and v < n:
                        assert lhs > rhs


def make_weyl_heisenberg(d):
    """Return list of d^2 Weyl-Heisenberg unitaries X^a Z^b as mp.matrix."""
    w = mp.exp(mp.mpc(0, 2) * mp.pi / d)
    ops = []
    for a in range(d):
        for b in range(d):
            U = mp.zeros(d, d)
            for j in range(d):
                U[(j + a) % d, j] = w**(b * j)
            ops.append(U)
    return ops


def mp_kron(A, B):
    rA, cA = A.rows, A.cols
    rB, cB = B.rows, B.cols
    M = mp.zeros(rA * rB, cA * cB)
    for i in range(rA):
        for j in range(cA):
            aij = A[i, j]
            if aij != 0:
                for p in range(rB):
                    for q in range(cB):
                        M[i * rB + p, j * cB + q] = aij * B[p, q]
    return M


def check_weyl_heisenberg_averaging_and_theorems_50dps():
    # Construct a genuinely non-commuting entangled 2x2 rho and non-commuting full-rank 2x2 sigma!
    def cdec(re_s, im_s="0"):
        return mp.mpc(mp.mpf(re_s), mp.mpf(im_s))

    G_r = mp.matrix([
        [cdec("0.7", "0.2"), cdec("0.1", "-0.3")],
        [cdec("-0.2", "0.1"), cdec("0.4", "0.2")],
        [cdec("0.3", "-0.1"), cdec("-0.1", "0.5")],
        [cdec("0.5", "0.4"), cdec("0.2", "-0.1")],
    ])
    rho = G_r * G_r.H
    rho = rho / mp.re(sum(rho[i, i] for i in range(4)))

    G_s = mp.matrix([
        [cdec("1.5"), cdec("0.1", "0.2"), cdec("0.05"), cdec("-0.02", "0.03")],
        [cdec("0.05", "-0.1"), cdec("0.12"), cdec("0.01", "0.02"), cdec("0.03")],
        [cdec("-0.04"), cdec("0.02", "-0.01"), cdec("0.09"), cdec("0.01", "-0.02")],
        [cdec("0.03", "0.02"), cdec("-0.01"), cdec("0.02"), cdec("0.08")],
    ])
    sig = G_s * G_s.H
    sig = sig / mp.re(sum(sig[i, i] for i in range(4)))

    rhoA = mp_ptrace(rho, (2, 2), 0)
    rhoB = mp_ptrace(rho, (2, 2), 1)
    sigA = mp_ptrace(sig, (2, 2), 0)
    sigB = mp_ptrace(sig, (2, 2), 1)

    c = mpf_c((2, 2))  # 3/4
    W2 = make_weyl_heisenberg(2)
    avg_diff = mp.mpf(0)
    max_diff = mp.mpf("-1e9")
    for UA in W2:
        rA_u = UA * rhoA * UA.H
        sA_u = mp_S_rel(rA_u, sigA)
        for UB in W2:
            rB_u = UB * rhoB * UB.H
            sB_u = mp_S_rel(rB_u, sigB)
            UAB = mp_kron(UA, UB)
            rAB_u = UAB * rho * UAB.H
            sAB_u = mp_S_rel(rAB_u, sig)
            d_u = sAB_u - c * (sA_u + sB_u)
            avg_diff += d_u
            if d_u > max_diff:
                max_diff = d_u
    avg_diff /= 16

    # Exact RHS of Theorem 3(a)
    I4 = mp.eye(4) / 4
    I2 = mp.eye(2) / 2
    H_ab = mp_H_vn(rho)
    H_a = mp_H_vn(rhoA)
    H_b = mp_H_vn(rhoB)
    I_ab = H_a + H_b - H_ab
    F_det = mp_S_rel(I4, sig) - c * (mp_S_rel(I2, sigA) + mp_S_rel(I2, sigB))
    rhs_exact = (1 - c) * (mp.log(4) - H_ab) + c * I_ab + F_det

    err = abs(avg_diff - rhs_exact)
    print("Weyl-Heisenberg averaging identity err (50d):", mp.nstr(err, 12))
    assert err < mp.mpf("1e-45")
    assert F_det > 0
    assert rhs_exact > 0
    assert max_diff >= avg_diff - mp.mpf("1e-45")

    # Verify Theorem 3(b) global unitary inequality with remainder
    lrAB = sorted(mp_eigh_vals(rho), reverse=True)
    lrA = sorted(mp_eigh_vals(rhoA), reverse=True)
    lrB = sorted(mp_eigh_vals(rhoB), reverse=True)
    lsAB_up = mp_eigh_vals(sig)
    lsA_dn = sorted(mp_eigh_vals(sigA), reverse=True)
    lsB_dn = sorted(mp_eigh_vals(sigB), reverse=True)
    s_max_gu = mp_H_kl(lrAB, lsAB_up)
    s_min_a = mp_H_kl(lrA, lsA_dn)
    s_min_b = mp_H_kl(lrB, lsB_dn)
    assert s_max_gu - c * (s_min_a + s_min_b) >= rhs_exact - mp.mpf("1e-45")

    # Verify Theorem 2 quantum determinant inequality in 2x2x2 (tripartite non-commuting)
    # Build diagonal + small Hermitian off-diagonal perturbation
    sig3 = mp.zeros(8, 8)
    diag_w = [mp.mpf("0.85"), mp.mpf("0.03"), mp.mpf("0.02"), mp.mpf("0.02"),
              mp.mpf("0.02"), mp.mpf("0.02"), mp.mpf("0.02"), mp.mpf("0.02")]
    for i in range(8):
        sig3[i, i] = diag_w[i]
    sig3[0, 7] = cdec("0.01", "0.01")
    sig3[7, 0] = cdec("0.01", "-0.01")
    sig3[1, 6] = mp.mpf("0.005")
    sig3[6, 1] = mp.mpf("0.005")
    c3 = mpf_c((2, 2, 2))  # 7/12
    s3_joint = mp_S_rel(mp.eye(8) / 8, sig3)
    s3_margs = sum(mp_S_rel(mp.eye(2) / 2, mp_ptrace(sig3, (2, 2, 2), r)) for r in range(3))
    assert s3_joint > c3 * s3_margs
    print("Tripartite 2x2x2 quantum det margin (50d):  ", mp.nstr(s3_joint - c3 * s3_margs, 15))


def main():
    check_witnesses_50dps()
    check_pointwise_kernel_50dps()
    check_weyl_heisenberg_averaging_and_theorems_50dps()
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()