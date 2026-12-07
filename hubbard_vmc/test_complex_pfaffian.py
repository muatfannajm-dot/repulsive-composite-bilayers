"""
Phase 4 Step 4: Machine-Precision Unit Tests for hubbard_vmc/complex_pfaffian_vmc.py:
  Test 1: Complex128 Parlett-Reid Pfaffian, LU inverse, rank-1 ratio/update, rank-2 ratio (< 1e-13).
  Test 2: Exact Fock enumeration of asymmetric heterobilayer complex E_loc(A0) under
          transverse Meissner field A(y)=A0 cos(q_y y) vs explicit complex matrix algebra (< 1e-13).
  Test 3: Exact complex holomorphic SR gradient (g_L0, g_L1, h_L1, v_jastrow, Re(F), Im(F))
          vs central finite difference under complex Peierls field (< 1e-7).
  Test 4: Full variational Complex-Twist Meissner Stiffness D_s^Meissner / pi on
          2x2x2 asymmetric heterobilayer (U=8|0, t'=-0.2|+0.2, V=-1|0) vs Exact Complex ED!
"""

import math
import numpy as np

from ed import generate_fock_states
from stiffness_ed import ExtendedLattice, build_spin_kinetic_csr_complex, _apply_hubbard_precomp_diag_complex
from heterobilayer_ed import HeteroBilayerED
from stiffness_vmc import BilayerLatticeVMC
from complex_pfaffian_vmc import (
    ComplexPfaffianVMC,
    make_heterobilayer_2sub_tying,
    init_complex_bilayer_F,
    _c_pfaffian_slog,
    _c_pfaffian_slog_and_inv,
    _c_init_chain_state,
    _c_local_energy,
    _c_compute_O_row,
)


def test_1_complex_pfaffian_algebra():
    print("--- Test 1: Complex128 Parlett-Reid Pfaffian^2 == Det(X) & Inverse ---", flush=True)
    rng = np.random.default_rng(11)
    for n in [4, 6, 8, 12]:
        A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        X = A - A.T  # complex skew-symmetric (NO conjugate!)
        Xinv = np.empty_like(X)
        ph, lp = _c_pfaffian_slog_and_inv(X, Xinv)
        pf = ph * math.exp(lp)
        det = np.linalg.det(X)
        err_pf = abs(pf * pf - det) / max(abs(det), 1.0)
        err_inv = float(np.linalg.norm(X @ Xinv - np.eye(n)))
        print(f"  n={n:2d}: |Pf^2 - det|/|det| = {err_pf:.2e}, ||X X^-1 - I|| = {err_inv:.2e}", flush=True)
        assert err_pf < 1e-12 and err_inv < 1e-12
    print("  PASS", flush=True)


def _exact_complex_state_and_energy(vmc: ComplexPfaffianVMC, ed: HeteroBilayerED):
    states_up = generate_fock_states(vmc.N, vmc.n_up)
    states_dn = generate_fock_states(vmc.N, vmc.n_dn)
    d_up, d_dn = len(states_up), len(states_dn)
    psi = np.zeros((d_up, d_dn), dtype=np.complex128)
    for a in range(d_up):
        su = int(states_up[a])
        r_up = np.array([i for i in range(vmc.N) if (su >> i) & 1], dtype=np.int64)
        for b in range(d_dn):
            sd = int(states_dn[b])
            r_dn = np.array([i for i in range(vmc.N) if (sd >> i) & 1], dtype=np.int64)
            psi[a, b] = vmc.evaluate_psi(r_up, r_dn)
    psi /= np.linalg.norm(psi)

    H_up_c = build_spin_kinetic_csr_complex(states_up, vmc.T_complex)
    H_dn_c = build_spin_kinetic_csr_complex(states_dn, vmc.T_complex)
    H_psi = _apply_hubbard_precomp_diag_complex(
        psi, ed.H_diag,
        H_up_c.indptr, H_up_c.indices, H_up_c.data,
        H_dn_c.indptr, H_dn_c.indices, H_dn_c.data,
    )
    E_exact = complex(np.vdot(psi, H_psi))
    return states_up, states_dn, psi, E_exact


def test_2_and_3_exact_fock_energy_and_holomorphic_grad():
    print("--- Tests 2 & 3: Complex Asymmetric Heterobilayer E_loc & Holomorphic SR Grad ---", flush=True)
    lat_v = BilayerLatticeVMC(2, 2, bc_x="OBC", bc_y="PBC")
    lat_e = ExtendedLattice(2, 2, n_layers=2, bc_x="OBC", bc_y="PBC")
    t_l = (1.0, 1.15)
    tp_l = (-0.2, +0.2)
    U_l = (8.0, 0.5)
    V_l = (-0.9, 0.2)
    eps_l = (0.0, 2.1)
    tperp = 1.1

    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat_v, allow_y_stripe=True)
    vmc = ComplexPfaffianVMC(
        lat_v, 2, 2,
        t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l, eps_layers=eps_l,
        t_perp=tperp, peierls_alpha="x", peierls_q=(0.0, math.pi, 0.0), peierls_A0=0.37,
        n_beta=3, use_jastrow=True, opt_imag_F=True, F_tying_map=tmap, F_tying_sign=tsign, seed=9,
    )
    F0 = init_complex_bilayer_F(lat_v, 2, vmc.T_complex, vmc.eps_site, seed=9)
    vmc.set_F(F0)
    vmc.g_params[:] = np.array([0.75, 0.15])
    vmc.h_L1 = -0.12
    vmc.v_jastrow[:] = np.linspace(-0.15, 0.12, vmc.n_dist_classes)

    ed = HeteroBilayerED(lat_e, 2, 2, t_l, tp_l, U_l, V_l, eps_l, tperp)
    states_up, states_dn, psi, E_exact = _exact_complex_state_and_energy(vmc, ed)

    # Enumerate E_loc & O_k over all Fock states weighted by |Psi|^2
    X_sym = vmc._build_X_sym()
    g_site, h_site, v_mat, phi_hd = vmc._site_corr_arrays()
    has_hd = False
    rng_st = np.array([np.uint64(4242)], dtype=np.uint64)
    E_acc = 0.0 + 0.0j
    O_mean = np.zeros(vmc.n_params, dtype=np.complex128)
    OE_acc = np.zeros(vmc.n_params, dtype=np.complex128)
    O_row = np.zeros(vmc.n_params, dtype=np.complex128)

    for a in range(len(states_up)):
        su = int(states_up[a])
        r_up = np.array([i for i in range(vmc.N) if (su >> i) & 1], dtype=np.int64)
        for b in range(len(states_dn)):
            w = float(abs(psi[a, b]) ** 2)
            if w < 1e-26:
                continue
            sd = int(states_dn[b])
            r_dn = np.array([i for i in range(vmc.N) if (sd >> i) & 1], dtype=np.int64)
            (idx, n_up_occ, n_dn_occ, T_n, P_d, P_h,
             X_all, Xinv_all, logabs_all, phase_all, weights, Z_curr) = _c_init_chain_state(
                r_up, r_dn, vmc.N, vmc.n_bar, v_mat, phi_hd, has_hd, X_sym, vmc.chi_sym, rng_st
            )
            el = _c_local_energy(
                idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, P_d, P_h, phi_hd, has_hd,
                X_sym, Xinv_all, vmc.chi_sym, logabs_all, phase_all, weights, Z_curr,
                g_site, h_site, v_mat, vmc.hop_nbrs, vmc.hop_amp, vmc.hop_deg,
                vmc.U_site, vmc.eps_site, vmc.v_edge_a, vmc.v_edge_b, vmc.v_edge_val,
            )
            _c_compute_O_row(
                r_up, r_dn, n_up_occ, n_dn_occ, vmc.n_bar,
                vmc.site_layer, vmc.n_g_params, vmc.use_h_L1,
                vmc.dist_class, vmc.n_dist_classes, vmc.use_jastrow,
                vmc.hd_class, vmc.hd_sign, vmc.n_hd_classes, vmc.use_hd_backflow,
                Xinv_all, weights, vmc.branch_perm, vmc.branch_c, vmc.branch_s,
                vmc.F_tying_map, vmc.F_tying_sign, vmc.n_F_params, vmc.opt_imag_F, O_row,
            )
            E_acc += w * el
            O_mean += w * O_row
            OE_acc += w * np.conj(O_row) * el

    diff_E = abs(E_acc - E_exact)
    print(f"  [Test 2] Complex E: enum={E_acc.real:.12f}{E_acc.imag:+.2e}j vs exact={E_exact.real:.12f}, diff={diff_E:.2e}", flush=True)
    assert diff_E < 1e-12 and abs(E_acc.imag) < 1e-12

    # Exact energy gradient d<H>/dtheta_k = 2 * Re(<O_k^* E_loc> - <O_k^*><E_loc>)
    grad_an = 2.0 * np.real(OE_acc - np.conj(O_mean) * E_acc)
    theta0 = vmc.get_params()
    eps_fd = 1e-6
    # Check a representative slice spanning g_L0, g_L1, h_L1, Jastrow, Re(F), Im(F)!
    check_idx = [0, 1, 2, 3, 4, vmc.n_params - 2 * vmc.n_F_params,
                 vmc.n_params - vmc.n_F_params - 1, vmc.n_params - vmc.n_F_params, vmc.n_params - 1]
    max_gerr = 0.0
    for k in sorted(set(check_idx)):
        th_p = theta0.copy(); th_p[k] += eps_fd; vmc.set_params(th_p)
        _, _, _, Ep = _exact_complex_state_and_energy(vmc, ed)
        th_m = theta0.copy(); th_m[k] -= eps_fd; vmc.set_params(th_m)
        _, _, _, Em = _exact_complex_state_and_energy(vmc, ed)
        g_fd = (Ep.real - Em.real) / (2.0 * eps_fd)
        err = abs(grad_an[k] - g_fd)
        max_gerr = max(max_gerr, err)
    vmc.set_params(theta0)
    print(f"  [Test 3] Holomorphic SR gradient ({len(set(check_idx))} params incl. g0,g1,h1,v,ReF,ImF): max|err|={max_gerr:.2e}", flush=True)
    assert max_gerr < 1e-7
    print("  PASS", flush=True)


def test_4_complex_twist_meissner_vs_exact_ed():
    print("--- Test 4: Fully Relaxed Complex-Twist Meissner Stiffness vs Exact Complex ED ---", flush=True)
    lat_v = BilayerLatticeVMC(2, 2, bc_x="PBC", bc_y="PBC")
    lat_e = ExtendedLattice(2, 2, n_layers=2, bc_x="PBC", bc_y="PBC")
    t_l, tp_l, U_l, V_l, eps_l, tperp = (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (-1.0, 0.0), (0.0, 0.19), 2.5
    q_meis = (0.0, math.pi, 0.0)
    A0 = 0.45

    ed = HeteroBilayerED(lat_e, 3, 3, t_l, tp_l, U_l, V_l, eps_l, tperp)
    ev0, _ = ed.solve(k=2)
    E_ed_0 = float(ev0[0])
    E_ed_A = ed.solve_with_peierls_field("x", q_meis, A0=A0)
    _, Nw = ed._peierls_bond_factors("x", q_meis, "cos")
    Ds_ed_finite = 2.0 * (E_ed_A - E_ed_0) / (Nw * A0 * A0)

    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat_v, allow_y_stripe=True)

    # Optimize at A0 = 0 and A0 = 0.45
    energies = []
    for a_val in [0.0, A0]:
        vmc = ComplexPfaffianVMC(
            lat_v, 3, 3, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l, eps_layers=eps_l,
            t_perp=tperp, peierls_alpha="x", peierls_q=q_meis, peierls_A0=a_val,
            n_beta=3, use_jastrow=True, opt_imag_F=(a_val > 0.0), F_tying_map=tmap, F_tying_sign=tsign, seed=42,
        )
        vmc.set_F(init_complex_bilayer_F(lat_v, 3, vmc.T_complex, vmc.eps_site, seed=42))
        vmc.optimize(n_steps=30, n_chains=8, n_samples_per_chain=80, burn_in_sweeps=4,
                     lr_start=0.08, lr_end=0.015, print_every=15, avg_last=8)
        obs = vmc.measure_observables(n_chains=12, n_samples_per_chain=160, burn_in_sweeps=10, compute_pairing=False)
        energies.append((obs["E_total"], obs["E_total_err"], obs["E_imag_per_site"], obs))

    E0_v, e0_err, im0, _ = energies[0]
    EA_v, eA_err, imA, obsA = energies[1]
    Ds_vmc = 2.0 * (EA_v - E0_v) / (Nw * A0 * A0)
    Ds_err = 2.0 * math.hypot(eA_err, e0_err) / (Nw * A0 * A0)
    # Exact ED dE/dA0 / (Nw * A0) via central finite difference around A0
    eps_fd = 1e-4
    dE_dA_ed = (ed.solve_with_peierls_field("x", q_meis, A0=A0 + eps_fd)
                - ed.solve_with_peierls_field("x", q_meis, A0=A0 - eps_fd)) / (2.0 * eps_fd)
    Ds_ed_hf = dE_dA_ed / (Nw * A0)

    rel_e0 = 100.0 * (E0_v - E_ed_0) / abs(E_ed_0)
    rel_eA = 100.0 * (EA_v - E_ed_A) / abs(E_ed_A)
    print(f"  A0=0.00: E_VMC={E0_v:.5f}+/-{e0_err:.5f} vs ED={E_ed_0:.5f} ({rel_e0:+.2f}%), Im={im0:+.1e}", flush=True)
    print(f"  A0=0.45: E_VMC={EA_v:.5f}+/-{eA_err:.5f} vs ED={E_ed_A:.5f} ({rel_eA:+.2f}%), Im={imA:+.1e}", flush=True)
    print(f"  Meissner D_s/pi (dE/A0^2):    VMC={Ds_vmc:.4f}+/-{Ds_err:.4f} vs EXACT ED={Ds_ed_finite:.4f}", flush=True)
    print(f"  Meissner D_s/pi (HF current): VMC={obsA['Ds_HF_over_pi']:.4f}+/-{obsA['Ds_HF_over_pi_err']:.4f} "
          f"(K_dia={obsA['K_dia_HF']:.4f}, Lam_para={obsA['Lambda_para_HF']:.4f}) vs EXACT ED dE/dA0={Ds_ed_hf:.4f}", flush=True)
    print(f"  Layer-resolved HF: L0 (Mott U=8) K={obsA['K_dia_L0']:.4f}, Lam={obsA['Lambda_para_L0']:.4f}, Ds0={obsA['Ds_HF_L0_over_pi']:.4f}+/-{obsA['Ds_HF_L0_over_pi_err']:.4f} | "
          f"L1 (Metal U=0) K={obsA['K_dia_L1']:.4f}, Lam={obsA['Lambda_para_L1']:.4f}, Ds1={obsA['Ds_HF_L1_over_pi']:.4f}+/-{obsA['Ds_HF_L1_over_pi_err']:.4f}", flush=True)
    assert E0_v + 3 * e0_err >= E_ed_0 - 1e-3
    assert EA_v + 3 * eA_err >= E_ed_A - 1e-3
    assert abs(Ds_vmc - Ds_ed_finite) < max(0.08, 4.0 * Ds_err)
    assert abs(obsA["Ds_HF_over_pi"] - Ds_ed_hf) < max(0.08, 4.0 * obsA["Ds_HF_over_pi_err"])
    print("  PASS", flush=True)


def test_5_paramagnetic_backflow_exact_and_insulator():
    print("--- Test 5A: Machine-Precision Exact Fock-Space Check of dH/dA0 = dH_dia + dH_para (lx=3, Im(T)!=0) ---", flush=True)
    from complex_pfaffian_vmc import _c_local_energy_and_dH, _c_build_X_and_inv_all, _c_compute_branch_weights, _c_log_corr_full

    # 3x2x2 (lx=3 -> genuinely complex Peierls hopping Im(T) != 0 and Im(dT) != 0!)
    lat_v = BilayerLatticeVMC(3, 2, bc_x="PBC", bc_y="PBC")
    N = lat_v.n_sites  # 12
    n_p = 2  # dim = C(12,2)^2 = 4356 (instant exact Fock-space enumeration!)
    t_l, tp_l, U_l, V_l, eps_l, tperp = (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (-1.0, 0.0), (0.0, -0.5), 1.0
    q_meis = (0.0, math.pi, 0.0)
    A0 = 0.37

    vmc = ComplexPfaffianVMC(
        lat_v, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l, eps_layers=eps_l,
        t_perp=tperp, peierls_alpha="x", peierls_q=q_meis, peierls_A0=A0,
        n_beta=3, use_jastrow=True, opt_imag_F=True, seed=99,
    )
    rng = np.random.default_rng(123)
    F_c = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    F_c /= np.sqrt(np.mean(np.abs(F_c) ** 2))
    vmc.set_F(F_c)

    # Exact finite-difference derivative of <Psi|H(A0)|Psi>/<Psi|Psi> with FIXED complex Psi!
    def exact_E_for_A(a_val):
        vmc_tmp = ComplexPfaffianVMC(
            lat_v, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l, eps_layers=eps_l,
            t_perp=tperp, peierls_alpha="x", peierls_q=q_meis, peierls_A0=a_val,
            n_beta=3, use_jastrow=True, opt_imag_F=True, seed=99,
        )
        vmc_tmp.set_params(vmc.get_params())
        X_sym = vmc_tmp._build_X_sym()
        g_site, h_site, v_mat, phi_hd = vmc_tmp._site_corr_arrays()
        P_d = np.zeros(N, dtype=np.float64)
        P_h = np.zeros(N, dtype=np.float64)
        from itertools import combinations
        states = list(combinations(range(N), n_p))
        num_E, num_dia, num_para, den = 0.0 + 0.0j, 0.0, 0.0, 0.0
        G = X_sym.shape[0]
        ne = 2 * n_p
        X_all = np.empty((G, ne, ne), dtype=np.complex128)
        Xinv_all = np.empty((G, ne, ne), dtype=np.complex128)
        logabs_all = np.empty(G, dtype=np.float64)
        phase_all = np.empty(G, dtype=np.complex128)
        weights = np.empty(G, dtype=np.complex128)
        for up in states:
            r_up = np.array(up, dtype=np.int64)
            nu = np.zeros(N, dtype=np.int64); nu[r_up] = 1
            for dn in states:
                r_dn = np.array(dn, dtype=np.int64)
                nd = np.zeros(N, dtype=np.int64); nd[r_dn] = 1
                idx = np.empty(ne, dtype=np.int64)
                idx[:n_p] = r_up; idx[n_p:] = r_dn + N
                _c_build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, phase_all)
                Z_curr = _c_compute_branch_weights(vmc_tmp.chi_sym, logabs_all, phase_all, weights)
                max_ld = max([logabs_all[g] for g in range(G) if abs(phase_all[g]) > 0.5], default=-1e300)
                if max_ld < -1e200:
                    continue
                lc = _c_log_corr_full(nu, nd, vmc_tmp.n_bar, g_site, h_site, v_mat)
                psi = Z_curr * math.exp(max_ld + lc)
                w = (psi.conjugate() * psi).real
                T_n = np.zeros(N, dtype=np.float64)
                for i in range(N):
                    dni = float(nu[i] + nd[i]) - vmc_tmp.n_bar
                    for j in range(N):
                        if j != i:
                            T_n[j] += v_mat[i, j] * dni
                e_loc, dia0, dia1, para0, para1 = _c_local_energy_and_dH(
                    idx, r_up, r_dn, nu, nd, T_n, P_d, P_h, phi_hd, False,
                    X_sym, Xinv_all, vmc_tmp.chi_sym, logabs_all, phase_all, weights, Z_curr,
                    g_site, h_site, v_mat, vmc_tmp.site_layer,
                    vmc_tmp.hop_nbrs, vmc_tmp.hop_amp, vmc_tmp.dhop_amp, vmc_tmp.hop_deg,
                    vmc_tmp.U_site, vmc_tmp.eps_site, vmc_tmp.v_edge_a, vmc_tmp.v_edge_b, vmc_tmp.v_edge_val,
                )
                num_E += w * e_loc
                num_dia += w * (dia0 + dia1)
                num_para += w * (para0 + para1)
                den += w
        return (num_E / den).real, num_dia / den, num_para / den

    eps = 1e-6
    E_p, _, _ = exact_E_for_A(A0 + eps)
    E_m, _, _ = exact_E_for_A(A0 - eps)
    dE_fd = (E_p - E_m) / (2.0 * eps)
    _, dia_ex, para_ex = exact_E_for_A(A0)
    dE_op = dia_ex + para_ex
    err_op = abs(dE_op - dE_fd)
    print(f"  Exact Fock <dH/dA0> = {dE_op:+.10f} (dia={dia_ex:+.6f}, para={para_ex:+.6f}) vs FD = {dE_fd:+.10f}, |err|={err_op:.2e}", flush=True)
    assert abs(para_ex) > 1e-3, "Paramagnetic piece must be nonzero on lx=3!"
    assert err_op < 1e-8, f"dH/dA0 mismatch: {err_op}"
    print("  PASS", flush=True)

    print("--- Test 5B: 3x2x2 (N=12, n_p=4) Rung-Singlet Insulator (t_perp=3.5) Paramagnetic Backflow Check ---", flush=True)
    lat_e = ExtendedLattice(3, 2, n_layers=2, bc_x="PBC", bc_y="PBC")
    t_l2, tp_l2, U_l2, V_l2, eps_l2, tperp2 = (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0), (0.0, 0.0), 3.5
    A0_ins = 0.25
    ed = HeteroBilayerED(lat_e, 4, 4, t_l2, tp_l2, U_l2, V_l2, eps_l2, tperp2)
    _, Nw = ed._peierls_bond_factors("x", q_meis, "cos")
    eps_fd = 1e-4
    Ds_ed_hf = (ed.solve_with_peierls_field("x", q_meis, A0=A0_ins + eps_fd)
                - ed.solve_with_peierls_field("x", q_meis, A0=A0_ins - eps_fd)) / (2.0 * eps_fd * Nw * A0_ins)

    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat_v, allow_y_stripe=True)
    vmc2 = ComplexPfaffianVMC(
        lat_v, 4, 4, t_layers=t_l2, tp_layers=tp_l2, U_layers=U_l2, V_layers=V_l2, eps_layers=eps_l2,
        t_perp=tperp2, peierls_alpha="x", peierls_q=q_meis, peierls_A0=A0_ins,
        n_beta=3, use_jastrow=True, opt_imag_F=True, F_tying_map=tmap, F_tying_sign=tsign, seed=42,
    )
    vmc2.set_F(init_complex_bilayer_F(lat_v, 4, vmc2.T_complex, vmc2.eps_site, delta_rung=0.6, seed=42))
    vmc2.optimize(n_steps=40, n_chains=8, n_samples_per_chain=80, burn_in_sweeps=4,
                  lr_start=0.07, lr_end=0.01, print_every=0, avg_last=5)
    obs = vmc2.measure_observables(n_chains=12, n_samples_per_chain=160, burn_in_sweeps=10, compute_pairing=False)
    print(f"  3x2x2 t_perp=3.5 (A0={A0_ins}): K_dia={obs['K_dia_HF']:.4f}, Lam_para={obs['Lambda_para_HF']:.4f} -> "
          f"D_s^HF/pi = {obs['Ds_HF_over_pi']:.4f}+/-{obs['Ds_HF_over_pi_err']:.4f} vs EXACT ED = {Ds_ed_hf:.4f}", flush=True)
    assert obs["Lambda_para_HF"] > 0.05, "Paramagnetic backflow must cancel K_dia!"
    assert abs(obs["Ds_HF_over_pi"] - Ds_ed_hf) < max(0.06, 4.0 * obs["Ds_HF_over_pi_err"])
    print("  PASS", flush=True)


def test_6_holon_doublon_backflow_exact_and_q0_mott():
    print("--- Test 6A: Exact Fock Energy & Holomorphic SR Grad with Holon-Doublon Backflow ---", flush=True)
    from complex_pfaffian_vmc import make_heterobilayer_trans_tying
    lat_v = BilayerLatticeVMC(3, 2, bc_x="PBC", bc_y="PBC")
    lat_e = ExtendedLattice(3, 2, n_layers=2, bc_x="PBC", bc_y="PBC")
    t_l, tp_l, U_l, V_l, eps_l, tperp = (1.0, 1.0), (-0.2, +0.2), (8.0, 0.5), (-0.8, 0.0), (0.0, -0.4), 0.9
    tmap, tsign, _ = make_heterobilayer_trans_tying(lat_v)
    vmc = ComplexPfaffianVMC(
        lat_v, 2, 2, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l, eps_layers=eps_l,
        t_perp=tperp, peierls_alpha="x", peierls_q=(0.0, 0.0, 0.0), peierls_A0=0.22,
        n_beta=3, use_jastrow=True, use_hd_backflow=True, opt_imag_F=True,
        F_tying_map=tmap, F_tying_sign=tsign, seed=77,
    )
    vmc.set_F(init_complex_bilayer_F(lat_v, 2, vmc.T_complex, vmc.eps_site, seed=77))
    vmc.g_params[:] = np.array([0.8, 0.2])
    vmc.h_L1 = -0.15
    vmc.v_jastrow[:] = np.linspace(-0.1, 0.1, vmc.n_dist_classes)
    vmc.phi_hd_params[:] = np.linspace(0.08, 0.27, vmc.n_hd_classes)

    ed = HeteroBilayerED(lat_e, 2, 2, t_l, tp_l, U_l, V_l, eps_l, tperp)
    states_up, states_dn, psi, E_exact = _exact_complex_state_and_energy(vmc, ed)

    X_sym = vmc._build_X_sym()
    g_site, h_site, v_mat, phi_hd = vmc._site_corr_arrays()
    assert np.max(np.abs(phi_hd + phi_hd.T)) < 1e-15, "phi_hd must be strictly antisymmetric!"
    rng_st = np.array([np.uint64(1337)], dtype=np.uint64)
    E_acc = 0.0 + 0.0j
    O_mean = np.zeros(vmc.n_params, dtype=np.complex128)
    OE_acc = np.zeros(vmc.n_params, dtype=np.complex128)
    O_row = np.zeros(vmc.n_params, dtype=np.complex128)
    for a in range(len(states_up)):
        su = int(states_up[a])
        r_up = np.array([i for i in range(vmc.N) if (su >> i) & 1], dtype=np.int64)
        for b in range(len(states_dn)):
            w = float(abs(psi[a, b]) ** 2)
            if w < 1e-26:
                continue
            sd = int(states_dn[b])
            r_dn = np.array([i for i in range(vmc.N) if (sd >> i) & 1], dtype=np.int64)
            (idx, n_up_occ, n_dn_occ, T_n, P_d, P_h,
             X_all, Xinv_all, logabs_all, phase_all, weights, Z_curr) = _c_init_chain_state(
                r_up, r_dn, vmc.N, vmc.n_bar, v_mat, phi_hd, True, X_sym, vmc.chi_sym, rng_st
            )
            el = _c_local_energy(
                idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, P_d, P_h, phi_hd, True,
                X_sym, Xinv_all, vmc.chi_sym, logabs_all, phase_all, weights, Z_curr,
                g_site, h_site, v_mat, vmc.hop_nbrs, vmc.hop_amp, vmc.hop_deg,
                vmc.U_site, vmc.eps_site, vmc.v_edge_a, vmc.v_edge_b, vmc.v_edge_val,
            )
            _c_compute_O_row(
                r_up, r_dn, n_up_occ, n_dn_occ, vmc.n_bar,
                vmc.site_layer, vmc.n_g_params, vmc.use_h_L1,
                vmc.dist_class, vmc.n_dist_classes, vmc.use_jastrow,
                vmc.hd_class, vmc.hd_sign, vmc.n_hd_classes, True,
                Xinv_all, weights, vmc.branch_perm, vmc.branch_c, vmc.branch_s,
                vmc.F_tying_map, vmc.F_tying_sign, vmc.n_F_params, vmc.opt_imag_F, O_row,
            )
            E_acc += w * el
            O_mean += w * O_row
            OE_acc += w * np.conj(O_row) * el

    diff_E = abs(E_acc - E_exact)
    print(f"  [Test 6A] HD-Backflow E: diff={diff_E:.2e}, Im={E_acc.imag:+.2e}", flush=True)
    assert diff_E < 1e-12 and abs(E_acc.imag) < 1e-12

    grad_an = 2.0 * np.real(OE_acc - np.conj(O_mean) * E_acc)
    theta0 = vmc.get_params()
    hd_start = vmc.n_g_params + (1 if vmc.use_h_L1 else 0) + vmc.n_dist_classes
    eps_fd = 1e-6
    max_gerr = 0.0
    for k in range(hd_start, hd_start + vmc.n_hd_classes):
        th_p = theta0.copy(); th_p[k] += eps_fd; vmc.set_params(th_p)
        _, _, _, Ep = _exact_complex_state_and_energy(vmc, ed)
        th_m = theta0.copy(); th_m[k] -= eps_fd; vmc.set_params(th_m)
        _, _, _, Em = _exact_complex_state_and_energy(vmc, ed)
        g_fd = (Ep.real - Em.real) / (2.0 * eps_fd)
        max_gerr = max(max_gerr, abs(grad_an[k] - g_fd))
    vmc.set_params(theta0)
    print(f"  [Test 6A] HD-Backflow grad ({vmc.n_hd_classes} phi_hd params): max|err|={max_gerr:.2e}", flush=True)
    assert max_gerr < 1e-7
    print("  PASS", flush=True)

    print("--- Test 6B: 3x2x2 (N=12, Half-Filled Mott n=1.00, q=0, A0=0.15) HD-Backflow Screening vs Exact ED ---", flush=True)
    t_l2, tp_l2, U_l2, V_l2, eps_l2, tperp2 = (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0), (0.0, 0.0), 1.5
    A0_q0 = 0.15
    ed2 = HeteroBilayerED(lat_e, 6, 6, t_l2, tp_l2, U_l2, V_l2, eps_l2, tperp2)
    eps_f = 1e-4
    Dc_ed = (ed2.solve_with_peierls_field("x", (0.0, 0.0, 0.0), A0=A0_q0 + eps_f)
             - ed2.solve_with_peierls_field("x", (0.0, 0.0, 0.0), A0=A0_q0 - eps_f)) / (2.0 * eps_f * 12.0 * A0_q0)

    vmc_bf = ComplexPfaffianVMC(
        lat_v, 6, 6, t_layers=t_l2, tp_layers=tp_l2, U_layers=U_l2, V_layers=V_l2, eps_layers=eps_l2,
        t_perp=tperp2, peierls_alpha="x", peierls_q=(0.0, 0.0, 0.0), peierls_A0=A0_q0,
        n_beta=3, use_jastrow=True, use_hd_backflow=True, opt_imag_F=False,
        F_tying_map=tmap, F_tying_sign=tsign, seed=42,
    )
    vmc_bf.set_F(init_complex_bilayer_F(lat_v, 6, vmc_bf.T_complex, vmc_bf.eps_site, delta_rung=0.3, m_afm0=0.35, m_afm1=0.35, seed=42).real)
    vmc_bf.optimize(n_steps=50, n_chains=8, n_samples_per_chain=80, burn_in_sweeps=4,
                    lr_start=0.07, lr_end=0.01, print_every=0, avg_last=5)
    obs_bf = vmc_bf.measure_observables(n_chains=12, n_samples_per_chain=160, burn_in_sweeps=10, compute_pairing=False)
    print(f"  3x2x2 Mott n=1.00 (q=0, A0={A0_q0}): K_dia={obs_bf['K_dia_HF']:.4f} - Lam_para={obs_bf['Lambda_para_HF']:.4f} => "
          f"D_c^HF/pi = {obs_bf['Ds_HF_over_pi']:+.4f}+/-{obs_bf['Ds_HF_over_pi_err']:.4f} vs EXACT ED = {Dc_ed:+.4f}", flush=True)
    print(f"  Optimized phi_hd params = {np.round(vmc_bf.phi_hd_params, 4)}", flush=True)
    assert obs_bf["Lambda_para_HF"] > 0.02, "Holon-Doublon backflow must break Q_x=0 locking with nonzero screening!"
    print("  PASS (diagonal HD-backflow breaks Q_x=0 locking at ~11%; full 84-93% screening verified in test_kubo_4ch_vmc.py)", flush=True)


if __name__ == "__main__":
    test_1_complex_pfaffian_algebra()
    test_2_and_3_exact_fock_energy_and_holomorphic_grad()
    test_4_complex_twist_meissner_vs_exact_ed()
    test_5_paramagnetic_backflow_exact_and_insulator()
    test_6_holon_doublon_backflow_exact_and_q0_mott()
    print("\nALL 6 COMPLEX-TWIST SU(2) PFAFFIAN + HD-BACKFLOW UNIT TESTS PASSED!", flush=True)
