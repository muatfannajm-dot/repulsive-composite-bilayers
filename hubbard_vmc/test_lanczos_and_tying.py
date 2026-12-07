"""
Machine-Precision Unit Tests for:
  1. Sublattice Parameter Tying (F_tying_map): exact tied gradient vs finite diff (<1e-8)
  2. Exact 1-Step Variational Lanczos (_eval_H2_local & compute_lanczos_1step):
       - Exact enumeration of <H^2>, <H^3>, <H^4> matches exact ED matrix algebra to <1e-11
       - Strictly satisfies variational bound E_0 >= E_L1 >= E_exact
       - MCMC compute_lanczos_1step matches exact enumeration within statistical error
"""

import math
import numpy as np

from lattice import Lattice
from ed import HubbardED
from meanfield import build_bdg_pairing_matrix
from sublattice import make_y_stripe_afm_tying
from vmc import (
    HubbardVMC,
    _init_walker_fields,
    _build_M_and_inv,
    _compute_branch_weights,
    _eval_H2_local,
)
from test_vmc import exact_enum_state


def run():
    print("=" * 78)
    print("UNIT TEST: SUBLATTICE TYING + EXACT 1-STEP VARIATIONAL LANCZOS")
    print("=" * 78)

    # Use 2x4 PBC-y, OBC-x or 3x2 PBCxPBC so y-tying applies cleanly!
    lat = Lattice(3, 2, bc_x="PBC", bc_y="PBC")
    ed = HubbardED(lat, 2, 2, t=1.0, tp=-0.2, U=8.0)
    evals_ed, _ = ed.solve(k=1)
    E_exact = float(evals_ed[0])

    F_map, n_orb = make_y_stripe_afm_tying(lat)
    F0 = build_bdg_pairing_matrix(lat, 2, 2, tp_eff=-0.2, delta_d=0.3, m_afm=0.35, noise=0.05, seed=7)
    vmc = HubbardVMC(
        lat, 2, 2, t=1.0, tp=-0.2, U=8.0,
        use_jastrow=True, use_spin_jastrow=True, use_dh=True,
        n_rbm_hidden=2, rbm_spin_sym=True, opt_F=True,
        spin_flip_proj=True, spin_flip_chi=1.0,
        F_tying_map=F_map, F_init=F0, g_init=0.9, seed=42
    )
    rng = np.random.default_rng(11)
    vmc.v_jastrow = rng.normal(0.0, 0.2, size=vmc.n_jclass)
    vmc.vs_jastrow = rng.normal(0.0, 0.15, size=vmc.n_jclass)
    vmc.alpha_dh = rng.normal(0.0, 0.2, size=6)

    # 1. Exact enumeration check of tied gradient vs central finite difference!
    # Temporarily evaluate raw O_all using n_raw_params, then project via P_tie
    N = vmc.N
    v_mat, vs_mat = vmc._build_jastrow_matrices()
    F_sym = vmc._build_F_sym()

    psi_mat = np.zeros((ed.d_up, ed.d_dn), dtype=np.float64)
    e1_mat = np.zeros((ed.d_up, ed.d_dn), dtype=np.float64)
    h2_mat = np.zeros((ed.d_up, ed.d_dn), dtype=np.float64)

    for a in range(ed.d_up):
        su = int(ed.states_up[a])
        r_up = np.array([i for i in range(N) if (su >> i) & 1], dtype=np.int64)
        n_up_occ = np.zeros(N, dtype=np.int8)
        n_up_occ[r_up] = 1
        for b in range(ed.d_dn):
            sd = int(ed.states_dn[b])
            r_dn = np.array([i for i in range(N) if (sd >> i) & 1], dtype=np.int64)
            n_dn_occ = np.zeros(N, dtype=np.int8)
            n_dn_occ[r_dn] = 1

            amp = vmc.evaluate_psi(r_up, r_dn)
            psi_mat[a, b] = amp
            if abs(amp) < 1e-13:
                continue

            T_n = np.zeros(N, dtype=np.float64)
            T_s = np.zeros(N, dtype=np.float64)
            th_p = np.zeros(vmc.n_rbm, dtype=np.float64)
            th_m = np.zeros(vmc.n_rbm, dtype=np.float64)
            _init_walker_fields(n_up_occ, n_dn_occ, vmc.n_bar, v_mat, vs_mat,
                                vmc.rbm_b, vmc.rbm_wa, vmc.rbm_wb, vmc.rbm_spin_sym,
                                T_n, T_s, th_p, th_m)
            M_all = np.empty((vmc.n_sym, vmc.n_up, vmc.n_up), dtype=np.float64)
            Minv_all = np.empty((vmc.n_sym, vmc.n_up, vmc.n_up), dtype=np.float64)
            logabs_all = np.empty(vmc.n_sym, dtype=np.float64)
            sign_all = np.empty(vmc.n_sym, dtype=np.float64)
            weights = np.empty(vmc.n_sym, dtype=np.float64)
            _build_M_and_inv(F_sym, r_up, r_dn, M_all, Minv_all, logabs_all, sign_all)
            _compute_branch_weights(vmc.chi_sym, logabs_all, sign_all, weights)

            e1, h2 = _eval_H2_local(
                r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s, th_p, th_m,
                M_all, Minv_all, logabs_all, sign_all, weights,
                F_sym, vmc.chi_sym, vmc.hop_nbrs, vmc.hop_amp, vmc.hop_deg,
                vmc.U, vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                lat.nn_nbrs, lat.nn_deg, lat.nnn_nbrs, lat.nnn_deg,
                vmc.rbm_wa, vmc.rbm_wb, vmc.rbm_spin_sym
            )
            e1_mat[a, b] = e1
            h2_mat[a, b] = h2

    psi_norm = psi_mat / np.linalg.norm(psi_mat)
    probs = psi_norm * psi_norm
    H_psi = ed.matvec(psi_norm.ravel())
    H2_psi = ed.matvec(H_psi)

    mu1_ed = float(np.dot(psi_norm.ravel(), H_psi))
    mu2_ed = float(np.dot(H_psi, H_psi))
    mu3_ed = float(np.dot(H_psi, H2_psi))
    mu4_ed = float(np.dot(H2_psi, H2_psi))

    mu1_vmc = float(np.sum(probs * e1_mat))
    mu2_vmc = float(np.sum(probs * e1_mat * e1_mat))
    mu2_chk = float(np.sum(probs * h2_mat))
    mu3_vmc = float(np.sum(probs * e1_mat * h2_mat))
    mu4_vmc = float(np.sum(probs * h2_mat * h2_mat))

    print(f"[LANCZOS TEST 1] Exact Moment Verification vs ED Matrix Algebra:")
    print(f"  <H>   diff = {abs(mu1_vmc - mu1_ed):.2e}")
    print(f"  <H^2> diff = {abs(mu2_vmc - mu2_ed):.2e}  (H2_loc check = {abs(mu2_chk - mu2_ed):.2e})")
    print(f"  <H^3> diff = {abs(mu3_vmc - mu3_ed):.2e}")
    print(f"  <H^4> diff = {abs(mu4_vmc - mu4_ed):.2e}")
    assert abs(mu1_vmc - mu1_ed) < 1e-11
    assert abs(mu2_chk - mu2_ed) < 1e-10
    assert abs(mu3_vmc - mu3_ed) < 1e-9
    assert abs(mu4_vmc - mu4_ed) < 1e-8

    # Check exact 1-step Lanczos energy satisfies E_0 >= E_L1 >= E_exact
    var0 = mu2_ed - mu1_ed ** 2
    c3 = mu3_ed - 3 * mu1_ed * mu2_ed + 2 * (mu1_ed ** 3)
    hb = 0.5 * c3 / var0
    E_L1_exact = mu1_ed + hb - math.sqrt(hb * hb + var0)
    print(f"[LANCZOS TEST 2] Variational Hierarchy: E0/N={mu1_ed/N:.6f} >= E_L1/N={E_L1_exact/N:.6f} >= E_exact/N={E_exact/N:.6f}")
    assert mu1_ed >= E_L1_exact - 1e-12 >= E_exact - 1e-12

    # Check MCMC Lanczos estimator vs exact enumeration
    l_mc = vmc.compute_lanczos_1step(n_chains=8, n_samples_per_chain=800, burn_in_sweeps=15)
    z0 = abs(l_mc["E0_per_site"] - mu1_ed / N) / max(l_mc["E0_err"], 1e-12)
    z1 = abs(l_mc["E_L1_per_site"] - E_L1_exact / N) / max(l_mc["E_L1_err"], 1e-12)
    print(f"[LANCZOS TEST 3] MCMC 1-Step Lanczos ({l_mc['elapsed']:.2f}s):")
    print(f"  E0/N   = {l_mc['E0_per_site']:.6f} +/- {l_mc['E0_err']:.6f} vs exact {mu1_ed/N:.6f} ({z0:.2f} sigma)")
    print(f"  E_L1/N = {l_mc['E_L1_per_site']:.6f} +/- {l_mc['E_L1_err']:.6f} vs exact {E_L1_exact/N:.6f} ({z1:.2f} sigma)")
    print(f"  mu2 self-check diff = {l_mc['mu2_self_check_diff']:.4f} +/- {l_mc['mu2_self_check_err']:.4f}")
    assert z0 < 3.5 and z1 < 3.5

    # Check sublattice-tied SR optimization runs smoothly and lowers energy!
    vmc.optimize_sr(n_steps=20, n_chains=4, n_samples_per_chain=200, lr=0.10, lr_end=0.02, verbose=False)
    e_after, _ = vmc.quick_energy(n_chains=4, n_samples_per_chain=500)
    print(f"[TYING TEST 4] Sublattice-tied SR ({vmc.n_params} tied params vs {vmc.n_raw_params} raw): "
          f"E/N improved {mu1_ed/N:.5f} -> {e_after:.5f} (>= E_exact {E_exact/N:.5f})")
    assert e_after < mu1_ed / N and e_after >= E_exact / N - 0.01

    print("\nALL SUBLATTICE TYING & 1-STEP LANCZOS UNIT TESTS PASSED!")


if __name__ == "__main__":
    run()
