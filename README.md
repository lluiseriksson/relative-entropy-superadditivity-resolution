# Exact Resolution of the Modified Relative-Entropy Super-Additivity Conjectures

Companion verification repository for **"Exact Resolution of the Modified Relative-Entropy Super-Additivity Conjectures via a Sharp Multipartite Quantum Determinant Inequality"** by **Lluis Eriksson**.

## Overview of Results

This repository independently verifies the complete resolution of the three unitary-orbit modified super-additivity conjectures for quantum relative entropy formulated by Zhang, Wu, and Fei (*Phys. Lett. A* 377, 2013) and Zhang, He, and Tao (*Int. J. Theor. Phys.* 53, 2014; `arXiv:1305.2023`):

1. **All-Dimension Refutation (Theorem 1):** Unified $k$-partite refutation showing $\inf \Delta_{\mathrm{opt}} = -\infty$ for all $(d_1,\dots,d_k) \in \mathbb{Z}_{\ge 2}^k$ (acknowledging the independent October 18, 2026 TruReturing public disclosure of the bipartite counterexample mechanism), witnessed explicitly on two qubits by $\rho_{AB} = I_4/4$, $\sigma_{AB} = \mathrm{diag}(7/10, 1/10, 1/10, 1/10)$, giving $\Delta_{\mathrm{opt}} = \frac{1}{4}\ln(4096/4375) \in [-0.016473908019, -0.016473908018]$ nats.
2. **Sharp Multipartite Quantum Determinant Inequality (Theorem 2):** For all $k \ge 2$, $(d_1,\dots,d_k) \in \mathbb{Z}_{\ge 2}^k$ ($D = \prod d_r$), and $\sigma \in \mathcal{D}_{++}(\bigotimes_{r=1}^k \mathbb{C}^{d_r})$,
   $$S(I_D/D \,\|\, \sigma) \ge c(d_1,\dots,d_k) \sum_{r=1}^k S(I_{d_r}/d_r \,\|\, \sigma_r), \qquad c(d_1,\dots,d_k) := \frac{1 - 1/D}{\sum_{r=1}^k (1 - 1/d_r)},$$
   with equality iff $\sigma = I_D/D$.
3. **Unitary-Orbit Super-Additivity and Constant Hierarchy (Theorem 3):** Exact discrete Weyl-Heisenberg averaging yields both local-unitary and global-unitary inequalities with explicit remainder $(1 - c)(\ln D - H(\rho)) + c I_{\mathrm{tot}}(\rho)$ and proves the strict jump $C_{\mathrm{none}}^* = 1/k < C_{\mathrm{LU}}^* = C_{\mathrm{GU}}^* = c(d_1,\dots,d_k) < 1$.
4. **Pure-State Dimensional Dichotomy (Theorem 4):** Sharp pure-state constant $c_{\mathrm{pure}}(r) = r/(2(r-1))$ ($r = \min(m, n)$): Conjecture (A) holds for all pure states iff $\min(m, n) = 2$ and fails with unbounded deficit for all $m, n \ge 3$ (explicit $3\times 3$ rational witness).
5. **Positive Regimes, Local Directional Expansion, and Exact $2\times 2$ Phase Boundary (Theorem 5):** Product-state local-unitary super-additivity, exact local directional expansion (quadratic $\frac{D}{2}\eta^2 \mathrm{Tr}(H_{\mathrm{corr}}^2)$ when $H_{\mathrm{corr}} \neq 0$, fourth-order when $H_{\mathrm{corr}} = 0$), failure of uniform neighborhood positivity via the curved family $\sigma_t$ ($t = 1/10$ witness), and exact quintic-to-cubic boundary $\varepsilon_c \in [0.119655073298, 0.119655073299]$ ($\kappa_c \in [5.35735562, 5.35735563]$).

## Repository Structure and Verification Layers

- `paper/main.tex`, `paper/main.pdf`: Full self-contained manuscript.
- `requirements.txt`: Pinned Python verification dependencies (`mpmath==1.3.0`, `pytest==9.2.0`).
- `verify/verify_zero_float.py`: Pure standard-library Python exact-rational verifier (`AST_AUDIT=(0, 0, 0)`).
- `verify/hp_check.py`: 55-digit `mpmath` high-precision cross-check (`HP_ALL_PASS`).
- `tests/test_suite.py`: Adversarial `pytest -W error` test suite (exact `mpmath` negative controls, edge-case checks, structured Table 2 and manuscript enclosure parity, 100% Lean audit completeness).
- `lean/SuperadditivityResolution.lean`, `lean/AuditAxioms.lean`: Pure-Init Lean 4.36.0 formalization (`-DwarningAsError=true`, zero Mathlib, zero `sorry`/`admit`/`native_decide`, all 21 public theorem declarations audited to use only standard axioms in `{propext, Quot.sound}`).

## Reproducing All Checks

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
pytest -v -W error tests/test_suite.py
cd lean && lake build && lake env lean AuditAxioms.lean
```

## License

MIT License (see `LICENSE`).
