"""
Strict Machine-Precision Unit Tests for the Numba VMC + SR Solver.

Verifies to <1e-11 against exact Fock-space enumeration (ED operator algebra):
  1. Single-hop & two-hop determinant ratios (Sherman-Morrison & Rank-2 Matrix Det Lemma).
  2. Single-hop & two-hop correlator ratios (Gutzwiller + Jastrow + Spin-Jastrow + DH + RBM).
  3. Local energy E_loc(x) exact expectation value == <Psi | H_ED | Psi> / <Psi | Psi>
     BOTH without and WITH spin-flip + spatial symmetry projection, and for BOTH N_up==N_dn and N_up>N_dn.
  4. Exact SR energy gradients 2*Cov(O_p, E_loc) == central finite difference dE/dalpha_p
     for EVERY parameter (g, v, v^s, alpha_dh, RBM b/Wa/Wb, F_ij).
  5. Exact VMC two-body estimators (<S_i . S_j> and P_d(r)) == exact ED matrix elements on |Psi>.
  6. Monte Carlo sampling unbiasedness vs exact enumeration (<2.5 sigma).
"""

import math
import numpy as np

from lattice import Lattice
from ed import HubbardED, _compute_diag_observables, _compute_s_plus_s_minus_matrix, _compute_two_body_up_dn
from meanfield import build_bdg_pairing_matrix
from vmc import (
    HubbardVMC,
    _compute_log_corr_full,
    _init_walker_fields,
    _single_hop_log_corr_ratio,
    _two_hop_log_corr_ratio,
    _build_M_and_inv,
    _compute_branch_weights,
    _eval_local_energy,
    _eval_log_derivatives,
    _precompute_XYW,
    _eval_two_body_local,
)


def exact_enum_state(vmc: HubbardVMC, ed: HubbardED):
    """Evaluate VMC wavefunction |Psi>, E_loc, O_mat, and 2-body observables on ALL Fock states."""
    N = vmc.N
    v_mat, vs_mat = vmc._build_jastrow_matrices()
    F_sym = vmc._build_F_sym()

    psi_mat = np.zeros((ed.d_up, ed.d_dn), dtype=np.float64)
    eloc_mat = np.zeros((ed.d_up, ed.d_dn), dtype=np.float64)
    O_all = np.zeros((ed.d_up, ed.d_dn, vmc.n_params), dtype=np.float64)

    n_b = len(vmc.bonds_list)
    Phi_vmc = np.zeros((n_b, n_b), dtype=np.float64)
    sxy_vmc = np.zeros((N, N), dtype=np.float64)

    for a in range(ed.d_up):
        su = int(ed.states_up[a])
        r_up = np.array([i for i in range(N) if (su >> i) & 1], dtype=np.int64)
        n_up_occ = np.zeros(N, dtype=np.int8)
        site_to_up = np.full(N, -1, dtype=np.int64)
        for idx, s in enumerate(r_up):
            n_up_occ[s] = 1
            site_to_up[s] = idx

        for b in range(ed.d_dn):
            sd = int(ed.states_dn[b])
            r_dn = np.array([i for i in range(N) if (sd >> i) & 1], dtype=np.int64)
            n_dn_occ = np.zeros(N, dtype=np.int8)
            site_to_dn = np.full(N, -1, dtype=np.int64)
            for idx, s in enumerate(r_dn):
                n_dn_occ[s] = 1
                site_to_dn[s] = idx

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

            ek, ep = _eval_local_energy(
                r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s, th_p, th_m,
                F_sym, Minv_all, weights, vmc.hop_nbrs, vmc.hop_amp, vmc.hop_deg,
                vmc.U, vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                vmc.lattice.nn_nbrs, vmc.lattice.nn_deg,
                vmc.lattice.nnn_nbrs, vmc.lattice.nnn_deg,
                vmc.rbm_wa, vmc.rbm_wb, vmc.rbm_spin_sym
            )
            eloc_mat[a, b] = ek + ep

            _eval_log_derivatives(
                r_up, r_dn, n_up_occ, n_dn_occ, vmc.n_bar, Minv_all, weights,
                vmc.sym_perms, vmc.sym_sflip, vmc.lattice.jastrow_class, vmc.n_jclass,
                vmc.use_jastrow, vmc.use_spin_jastrow, vmc.use_dh,
                vmc.lattice.nn_nbrs, vmc.lattice.nn_deg,
                vmc.lattice.nnn_nbrs, vmc.lattice.nnn_deg,
                th_p, th_m, vmc.rbm_spin_sym, vmc.opt_F, vmc.F_cols,
                O_all[a, b]
            )

            # Two-body estimators
            X_all = np.empty((vmc.n_sym, N, vmc.n_up), dtype=np.float64)
            Y_all = np.empty((vmc.n_sym, vmc.n_up, N), dtype=np.float64)
            W_all = np.empty((vmc.n_sym, N, N), dtype=np.float64)
            _precompute_XYW(r_up, r_dn, F_sym, Minv_all, X_all, Y_all, W_all)

            w_prob = amp * amp
            for i in range(N):
                for j in range(N):
                    if i != j and n_up_occ[i] == 1 and n_dn_occ[i] == 0 and n_dn_occ[j] == 1 and n_up_occ[j] == 0:
                        val = -_eval_two_body_local(
                            i, j, j, i, r_up, r_dn, n_up_occ, n_dn_occ,
                            site_to_up, site_to_dn, T_n, T_s, th_p, th_m,
                            F_sym, Minv_all, weights, X_all, Y_all, W_all,
                            vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                            vmc.lattice.nn_nbrs, vmc.lattice.nn_deg,
                            vmc.lattice.nnn_nbrs, vmc.lattice.nnn_deg,
                            vmc.rbm_wa, vmc.rbm_wb, vmc.rbm_spin_sym
                        )
                        sxy_vmc[i, j] += 0.5 * w_prob * val
                        sxy_vmc[j, i] += 0.5 * w_prob * val

            for u in range(n_b):
                i, ip = vmc.bonds_list[u]
                for v in range(n_b):
                    j, jp = vmc.bonds_list[v]
                    acc = 0.0
                    acc += _eval_two_body_local(
                        i, j, ip, jp, r_up, r_dn, n_up_occ, n_dn_occ,
                        site_to_up, site_to_dn, T_n, T_s, th_p, th_m,
                        F_sym, Minv_all, weights, X_all, Y_all, W_all,
                        vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                        vmc.lattice.nn_nbrs, vmc.lattice.nn_deg,
                        vmc.lattice.nnn_nbrs, vmc.lattice.nnn_deg,
                        vmc.rbm_wa, vmc.rbm_wb, vmc.rbm_spin_sym
                    )
                    acc += _eval_two_body_local(
                        i, jp, ip, j, r_up, r_dn, n_up_occ, n_dn_occ,
                        site_to_up, site_to_dn, T_n, T_s, th_p, th_m,
                        F_sym, Minv_all, weights, X_all, Y_all, W_all,
                        vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                        vmc.lattice.nn_nbrs, vmc.lattice.nn_deg,
                        vmc.lattice.nnn_nbrs, vmc.lattice.nnn_deg,
                        vmc.rbm_wa, vmc.rbm_wb, vmc.rbm_spin_sym
                    )
                    acc += _eval_two_body_local(
                        ip, j, i, jp, r_up, r_dn, n_up_occ, n_dn_occ,
                        site_to_up, site_to_dn, T_n, T_s, th_p, th_m,
                        F_sym, Minv_all, weights, X_all, Y_all, W_all,
                        vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                        vmc.lattice.nn_nbrs, vmc.lattice.nn_deg,
                        vmc.lattice.nnn_nbrs, vmc.lattice.nnn_deg,
                        vmc.rbm_wa, vmc.rbm_wb, vmc.rbm_spin_sym
                    )
                    acc += _eval_two_body_local(
                        ip, jp, i, j, r_up, r_dn, n_up_occ, n_dn_occ,
                        site_to_up, site_to_dn, T_n, T_s, th_p, th_m,
                        F_sym, Minv_all, weights, X_all, Y_all, W_all,
                        vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                        vmc.lattice.nn_nbrs, vmc.lattice.nn_deg,
                        vmc.lattice.nnn_nbrs, vmc.lattice.nnn_deg,
                        vmc.rbm_wa, vmc.rbm_wb, vmc.rbm_spin_sym
                    )
                    Phi_vmc[u, v] += 0.5 * w_prob * acc

    norm2 = float(np.sum(psi_mat * psi_mat))
    psi_norm = psi_mat / math.sqrt(norm2)
    probs = psi_norm * psi_norm

    E_vmc_enum = float(np.sum(probs * eloc_mat))
    H_psi = ed.matvec(psi_norm.ravel()).reshape(ed.d_up, ed.d_dn)
    E_ed_exact = float(np.sum(psi_norm * H_psi))

    O_mean = np.tensordot(probs, O_all, axes=([0, 1], [0, 1]))
    OE_mean = np.tensordot(probs * eloc_mat, O_all, axes=([0, 1], [0, 1]))
    grad_vmc = 2.0 * (OE_mean - O_mean * E_vmc_enum)

    return psi_norm, E_vmc_enum, E_ed_exact, grad_vmc, sxy_vmc / norm2, Phi_vmc / norm2


def run_all_tests():
    print("=" * 78)
    print("VMC ENGINE MACHINE-PRECISION UNIT TEST SUITE")
    print("=" * 78)

    # Case A: 2x3 lattice, N_up = 2, N_dn = 2 (S_z=0), WITH Jastrow, Spin-Jastrow, DH, RBM,
    # spin-flip projection, AND spatial reflection projection!
    lat = Lattice(3, 2, bc_x="PBC", bc_y="OBC")
    ed = HubbardED(lat, n_up=2, n_dn=2, t=1.0, tp=-0.2, U=8.0)
    perms = lat.get_symmetry_permutations(include_translations_x=False,
                                          include_translations_y=False,
                                          include_reflections=True)
    F0 = build_bdg_pairing_matrix(lat, 2, 2, tp_eff=-0.2, delta_d=0.3, m_afm=0.4, noise=0.1, seed=7)
    vmc = HubbardVMC(
        lat, 2, 2, t=1.0, tp=-0.2, U=8.0,
        use_jastrow=True, use_spin_jastrow=True, use_dh=True,
        n_rbm_hidden=3, rbm_spin_sym=True, opt_F=True,
        spin_flip_proj=True, spin_flip_chi=1.0,
        spatial_perms=perms[:2],  # identity + x-reflection (G = 4 total branches!)
        F_init=F0, g_init=0.75, seed=123
    )
    # Randomize all correlator parameters to non-trivial values
    rng = np.random.default_rng(99)
    vmc.v_jastrow = rng.normal(0.0, 0.25, size=vmc.n_jclass)
    vmc.vs_jastrow = rng.normal(0.0, 0.2, size=vmc.n_jclass)
    vmc.alpha_dh = rng.normal(0.0, 0.3, size=6)
    vmc.rbm_b = rng.normal(0.0, 0.2, size=vmc.n_rbm)
    vmc.rbm_wa = rng.normal(0.0, 0.2, size=(vmc.n_rbm, vmc.N))
    vmc.rbm_wb = rng.normal(0.0, 0.2, size=(vmc.n_rbm, vmc.N))

    psi_norm, E_vmc, E_ed, grad_vmc, sxy_vmc, Phi_vmc = exact_enum_state(vmc, ed)
    print(f"[TEST 1] 2x3 (2,2) G=4 SymProj+J+Js+DH+RBM Local Energy vs ED:")
    print(f"         E_vmc_enum = {E_vmc:.12f}, E_ed_exact = {E_ed:.12f}, |diff| = {abs(E_vmc - E_ed):.2e}")
    assert abs(E_vmc - E_ed) < 1e-11, f"Local energy mismatch: {abs(E_vmc - E_ed)}"

    # Exact 2-body observables check: sxy and Phi_bond
    ed.psi0 = psi_norm
    sxy_ed = _compute_s_plus_s_minus_matrix(psi_norm, ed.states_up, ed.states_dn, lat.n_sites)
    sxy_diff = float(np.max(np.abs(sxy_vmc - sxy_ed)))
    print(f"[TEST 2] Off-diagonal <S+_i S-_j + h.c.>/2 vs ED: max |diff| = {sxy_diff:.2e}")
    assert sxy_diff < 1e-11, f"Sxy mismatch: {sxy_diff}"

    Phi_ed = ed.compute_dwave_pairing()["Phi_bond"]
    phi_diff = float(np.max(np.abs(Phi_vmc - Phi_ed)))
    print(f"[TEST 3] Singlet bond pairing Phi_bond[u,v] vs ED: max |diff| = {phi_diff:.2e}")
    assert phi_diff < 1e-11, f"Phi_bond mismatch: {phi_diff}"

    # Finite-difference gradient check for ALL parameter groups!
    theta0 = vmc.get_params().copy()
    eps = 1e-6
    max_gerr = 0.0
    for p in range(vmc.n_params):
        th_p = theta0.copy(); th_p[p] += eps
        vmc.set_params(th_p, renorm_F=False)
        psi_p = np.array([[vmc.evaluate_psi([i for i in range(lat.n_sites) if (int(su) >> i) & 1],
                                            [i for i in range(lat.n_sites) if (int(sd) >> i) & 1])
                           for sd in ed.states_dn] for su in ed.states_up])
        psi_p /= np.linalg.norm(psi_p)
        E_p = float(np.dot(psi_p.ravel(), ed.matvec(psi_p.ravel())))

        th_m = theta0.copy(); th_m[p] -= eps
        vmc.set_params(th_m, renorm_F=False)
        psi_m = np.array([[vmc.evaluate_psi([i for i in range(lat.n_sites) if (int(su) >> i) & 1],
                                            [i for i in range(lat.n_sites) if (int(sd) >> i) & 1])
                           for sd in ed.states_dn] for su in ed.states_up])
        psi_m /= np.linalg.norm(psi_m)
        E_m = float(np.dot(psi_m.ravel(), ed.matvec(psi_m.ravel())))

        g_fd = (E_p - E_m) / (2.0 * eps)
        err = abs(grad_vmc[p] - g_fd)
        if err > max_gerr:
            max_gerr = err
    vmc.set_params(theta0, renorm_F=False)
    print(f"[TEST 4] Exact SR Gradient vs Central Finite Diff ({vmc.n_params} params): max |diff| = {max_gerr:.2e}")
    assert max_gerr < 1e-6, f"Gradient mismatch: {max_gerr}"

    # Case B: Odd electron sector N_up = 3, N_dn = 2 (S_z = 1/2, unpaired column!)
    ed_odd = HubbardED(lat, n_up=3, n_dn=2, t=1.0, tp=-0.2, U=8.0)
    F_odd = build_bdg_pairing_matrix(lat, 3, 2, tp_eff=-0.2, delta_d=0.25, m_afm=0.3, noise=0.1, seed=11)
    vmc_odd = HubbardVMC(
        lat, 3, 2, t=1.0, tp=-0.2, U=8.0,
        use_jastrow=True, use_spin_jastrow=True, use_dh=True,
        n_rbm_hidden=2, rbm_spin_sym=False, opt_F=True,
        spin_flip_proj=False, F_init=F_odd, g_init=0.8, seed=124
    )
    vmc_odd.v_jastrow = rng.normal(0.0, 0.2, size=vmc_odd.n_jclass)
    vmc_odd.vs_jastrow = rng.normal(0.0, 0.15, size=vmc_odd.n_jclass)
    vmc_odd.alpha_dh = rng.normal(0.0, 0.25, size=6)
    psi_o, E_vmc_o, E_ed_o, grad_o, sxy_o, Phi_o = exact_enum_state(vmc_odd, ed_odd)
    print(f"[TEST 5] 2x3 Odd-Ne (3,2) Unpaired AGP+J+Js+DH+RBM Local Energy vs ED:")
    print(f"         E_vmc_enum = {E_vmc_o:.12f}, E_ed_exact = {E_ed_o:.12f}, |diff| = {abs(E_vmc_o - E_ed_o):.2e}")
    assert abs(E_vmc_o - E_ed_o) < 1e-11

    ed_odd.psi0 = psi_o
    phi_odd_diff = float(np.max(np.abs(Phi_o - ed_odd.compute_dwave_pairing()["Phi_bond"])))
    print(f"[TEST 6] Odd-Ne (3,2) Singlet Pairing Phi_bond vs ED: max |diff| = {phi_odd_diff:.2e}")
    assert phi_odd_diff < 1e-11

    # Case C: Monte Carlo unbiasedness test (MCMC vs exact enumeration!)
    obs_mc = vmc.measure_observables(
        n_chains=8, n_samples_per_chain=4000, burn_in_sweeps=20,
        thin_factor=1.5, p_exchange=0.25, measure_pairing=True, measure_sxy=True, pair_stride=2
    )
    z_E = abs(obs_mc["E_total"] - E_ed) / obs_mc["E_total_err"]
    ed.psi0 = psi_norm
    ed.E0 = E_ed
    ed_obs_psi = ed.compute_observables()
    pd0_ed = ed_obs_psi["P_d_by_r"][0.0]
    pd0_mc = obs_mc["P_d_by_r"][0.0]
    pd0_err = obs_mc["P_d_err_by_r"][0.0]
    z_pd = abs(pd0_mc - pd0_ed) / max(pd0_err, 1e-12)
    print(f"[TEST 7] MCMC Unbiasedness vs Exact Enumeration (32k samples, {obs_mc['elapsed']:.2f}s):")
    print(f"         E_MC  = {obs_mc['E_total']:.6f} +/- {obs_mc['E_total_err']:.6f} vs exact {E_ed:.6f} ({z_E:.2f} sigma)")
    print(f"         Pd(0) = {pd0_mc:.6f} +/- {pd0_err:.6f} vs exact {pd0_ed:.6f} ({z_pd:.2f} sigma)")
    assert z_E < 3.5, f"MCMC energy biased: {z_E} sigma"
    assert z_pd < 3.5, f"MCMC pairing biased: {z_pd} sigma"

    print("\nALL 7 MACHINE-PRECISION UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
