"""
Machine-Precision Unit Test Suite for SU(2) Spin-Singlet (S=0) Pfaffian mVMC Engine.

Verifies against exact Fock-space ED matrix algebra:
  1. Exact <S^2> == 0.000000000000 (< 1e-13) on strongly broken-symmetry F + G + J + DH
  2. Exact local energy E_loc (with N_beta=3 x 2 spatial ops = 6 branches) vs ED
  3. Exact off-diagonal spin-exchange <S+_i S-_j + h.c.>/2 via rank-2 Pfaffian vs ED
  4. Exact singlet bond pairing Phi_bond[u, v] via rank-1/rank-2 Pfaffian vs ED
  5. Exact analytic SR gradient (with signed sublattice tying!) vs central finite diffs
  6. Exact 1-step Lanczos moments <H>, <H^2>, <H^3>, <H^4> vs ED matrix algebra
  7. MCMC unbiasedness vs exact enumeration (E, <S^2>, P_d(0)) and 1-step Lanczos MCMC
"""

import math
import time
import numpy as np

from lattice import Lattice
from ed import HubbardED
from sublattice import build_signed_orbit_tying
from pfaffian_vmc import (
    PfaffianHubbardVMC,
    _build_X_and_inv_all,
    _pf_local_energy,
    _pf_compute_O_row,
    _pf_offdiag_spin_exchange,
    _pf_bond_pairing_matrix,
    _pf_local_H_and_H2,
)
from vmc import _compute_branch_weights


def build_exact_psi_vector(vmc: PfaffianHubbardVMC, ed: HubbardED) -> np.ndarray:
    """Enumerate Psi(x) over the full ED basis."""
    N = vmc.N
    psi = np.zeros((ed.d_up, ed.d_dn), dtype=np.float64)
    for a in range(ed.d_up):
        su = int(ed.states_up[a])
        r_up = np.array([i for i in range(N) if (su >> i) & 1], dtype=np.int64)
        for b in range(ed.d_dn):
            sd = int(ed.states_dn[b])
            r_dn = np.array([i for i in range(N) if (sd >> i) & 1], dtype=np.int64)
            psi[a, b] = vmc.evaluate_psi(r_up, r_dn)
    return psi


def run_all_tests():
    print("=" * 78)
    print("SU(2) PFAFFIAN mVMC MACHINE-PRECISION UNIT TEST SUITE")
    print("=" * 78)

    lat = Lattice(3, 2, bc_x="PBC", bc_y="PBC")
    N = lat.n_sites
    ed = HubbardED(lat, 2, 2, t=1.0, tp=-0.2, U=8.0)

    # Spatial projection: identity + y-reflection (2 spatial ops x 3 GL angles = 6 branches)
    p_id = np.arange(N, dtype=np.int64)
    p_ry = np.array([lat.site(int(lat.coords[i, 0]), (1 - int(lat.coords[i, 1])) % 2) for i in range(N)], dtype=np.int64)
    spatial_perms = [(p_id, 1.0), (p_ry, 1.0)]

    # Signed sublattice tying test: odd sign under y-swap? Use a valid non-trivial signed generator:
    # Gen: T_y with sign -1 (order 2 -> valid signed orbits!)
    def gen_ty_odd(i, j):
        x1, y1 = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        x2, y2 = int(lat.coords[j, 0]), int(lat.coords[j, 1])
        return lat.site(x1, (y1 + 1) % 2), lat.site(x2, (y2 + 1) % 2), -1

    fmap, fsign, n_orb = build_signed_orbit_tying(N, [gen_ty_odd])

    vmc = PfaffianHubbardVMC(
        lat, 2, 2, t=1.0, tp=-0.2, U=8.0, n_beta=3,
        spatial_perms=spatial_perms,
        use_jastrow=True, use_spin_jastrow=False, use_dh=True, opt_F=True,
        F_tying_map=fmap, F_tying_sign=fsign, seed=314
    )
    rng = np.random.default_rng(77)
    vmc.g_gutz = 0.65
    vmc.v_jastrow = 0.15 * rng.standard_normal(vmc.n_dist_classes)
    vmc.alpha_dh = 0.12 * rng.standard_normal(6)
    # Strongly asymmetric F (large triplet component) projected onto signed orbits
    vmc.set_F(rng.standard_normal((N, N)))

    # Build full exact wavefunction in ED space
    psi_raw = build_exact_psi_vector(vmc, ed)
    norm_sq = float(np.sum(psi_raw * psi_raw))
    assert norm_sq > 1e-8, "Norm vanished!"
    psi_ed = psi_raw / math.sqrt(norm_sq)

    # Exact ED observables on this state
    ed.psi0 = psi_ed.copy()
    Hpsi = ed.matvec(psi_ed.ravel()).reshape(ed.d_up, ed.d_dn)
    E_ed = float(np.sum(psi_ed * Hpsi))
    ed.E0 = E_ed
    obs_ed = ed.compute_observables(compute_full_pairing=True)

    # TEST 1: Exact <S^2> == 0 (since use_spin_jastrow=False and N_beta=3 eliminates S=1..5!)
    s2_exact = obs_ed["S_total_sq"]
    print(f"[TEST 1] Exact <S^2> of SU(2) N_beta=3 Pfaffian+G+Jn+DH state: {s2_exact:.3e}")
    assert abs(s2_exact) < 1e-13, f"<S^2> not zero: {s2_exact}"

    # Exact enumeration of VMC local estimators over all ED configurations
    X_sym = vmc._build_X_sym()
    v_mat, vs_mat = vmc._build_jastrow_matrices()
    empty1 = np.empty(0, dtype=np.float64)
    empty2 = np.empty((0, 0), dtype=np.float64)
    G = vmc.n_sym
    ne = 4
    X_all = np.empty((G, ne, ne), dtype=np.float64)
    Xinv_all = np.empty((G, ne, ne), dtype=np.float64)
    logabs_all = np.empty(G, dtype=np.float64)
    sign_all = np.empty(G, dtype=np.float64)
    weights = np.empty(G, dtype=np.float64)
    sxy_tmp = np.empty((N, N), dtype=np.float64)
    n_bonds = len(vmc.bond_a)
    phi_tmp = np.empty((n_bonds, n_bonds), dtype=np.float64)
    O_row = np.empty(vmc.n_params, dtype=np.float64)

    E_enum = 0.0
    H2_enum = 0.0
    E2_enum = 0.0
    H3_enum = 0.0
    H4_enum = 0.0
    sxy_enum = np.zeros((N, N), dtype=np.float64)
    phi_enum = np.zeros((n_bonds, n_bonds), dtype=np.float64)
    O_mean = np.zeros(vmc.n_params, dtype=np.float64)
    EO_mean = np.zeros(vmc.n_params, dtype=np.float64)

    for a in range(ed.d_up):
        su = int(ed.states_up[a])
        r_up = np.array([i for i in range(N) if (su >> i) & 1], dtype=np.int64)
        for b in range(ed.d_dn):
            w = float(psi_ed[a, b] ** 2)
            if w < 1e-26:
                continue
            sd = int(ed.states_dn[b])
            r_dn = np.array([i for i in range(N) if (sd >> i) & 1], dtype=np.int64)
            idx = np.concatenate([r_up, r_dn + N]).astype(np.int64)
            n_up_occ = np.zeros(N, dtype=np.int64); n_up_occ[r_up] = 1
            n_dn_occ = np.zeros(N, dtype=np.int64); n_dn_occ[r_dn] = 1
            T_n = v_mat @ ((n_up_occ + n_dn_occ).astype(np.float64) - vmc.n_bar)
            T_s = vs_mat @ (n_up_occ - n_dn_occ).astype(np.float64)

            _build_X_and_inv_all(X_sym, idx, X_all, Xinv_all, logabs_all, sign_all)
            Z = _compute_branch_weights(vmc.chi_sym, logabs_all, sign_all, weights)

            el = _pf_local_energy(
                idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
                X_sym, Xinv_all, vmc.chi_sym, logabs_all, sign_all, weights, Z,
                vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                vmc.nn_nbrs, vmc.nn_deg, vmc.nnn_nbrs, vmc.nnn_deg,
                empty1, empty1, empty2, empty2, False, vmc.hop_nbrs, vmc.hop_amp, vmc.hop_deg, vmc.U
            )
            el2, h2l = _pf_local_H_and_H2(
                idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
                X_sym, X_all, Xinv_all, vmc.chi_sym, logabs_all, sign_all, weights, Z,
                vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                vmc.nn_nbrs, vmc.nn_deg, vmc.nnn_nbrs, vmc.nnn_deg,
                vmc.hop_nbrs, vmc.hop_amp, vmc.hop_deg, vmc.U
            )
            assert abs(el - el2) < 1e-13

            E_enum += w * el
            E2_enum += w * (el * el)
            H2_enum += w * h2l
            H3_enum += w * (el * h2l)
            H4_enum += w * (h2l * h2l)

            _pf_offdiag_spin_exchange(
                idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
                X_sym, Xinv_all, vmc.chi_sym, logabs_all, sign_all, weights, Z,
                vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                vmc.nn_nbrs, vmc.nn_deg, vmc.nnn_nbrs, vmc.nnn_deg,
                empty1, empty1, empty2, empty2, False, sxy_tmp
            )
            sxy_enum += w * sxy_tmp

            up_pos = np.full(N, -1, dtype=np.int64)
            dn_pos = np.full(N, -1, dtype=np.int64)
            for k in range(2):
                up_pos[r_up[k]] = k
                dn_pos[r_dn[k]] = k
            _pf_bond_pairing_matrix(
                idx, r_up, r_dn, n_up_occ, n_dn_occ, up_pos, dn_pos, T_n, T_s,
                X_sym, Xinv_all, vmc.chi_sym, logabs_all, sign_all, weights, Z,
                vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                vmc.nn_nbrs, vmc.nn_deg, vmc.nnn_nbrs, vmc.nnn_deg,
                empty1, empty1, empty2, empty2, False, vmc.bond_a, vmc.bond_b, phi_tmp
            )
            phi_enum += w * phi_tmp

            _pf_compute_O_row(
                r_up, r_dn, n_up_occ, n_dn_occ, vmc.n_bar,
                vmc.dist_class, vmc.n_dist_classes, vmc.use_jastrow, vmc.use_spin_jastrow, vmc.use_dh,
                vmc.nn_nbrs, vmc.nn_deg, vmc.nnn_nbrs, vmc.nnn_deg, vmc.opt_F,
                Xinv_all, weights, vmc.branch_perm, vmc.branch_c, vmc.branch_s,
                vmc.F_tying_map, vmc.F_tying_sign, vmc.n_F_params, O_row
            )
            O_mean += w * O_row
            EO_mean += w * el * O_row

    # TEST 2: Local energy vs ED
    e_diff = abs(E_enum - E_ed)
    print(f"[TEST 2] Local energy E_vmc = {E_enum:.12f} vs E_ed = {E_ed:.12f}, |diff| = {e_diff:.2e}")
    assert e_diff < 1e-12

    # TEST 3: Off-diagonal <S+_i S-_j + h.c.>/2 vs ED
    sxy_ed = obs_ed["ss_corr"] - obs_ed["szsz_corr"]
    np.fill_diagonal(sxy_ed, 0.0)
    sxy_diff = float(np.max(np.abs(sxy_enum - sxy_ed)))
    print(f"[TEST 3] Off-diagonal <S+_i S-_j + h.c.>/2 vs ED: max |diff| = {sxy_diff:.2e}")
    assert sxy_diff < 1e-12

    # TEST 4: Singlet bond pairing Phi_bond[u, v] vs ED
    phi_ed = np.zeros((n_bonds, n_bonds), dtype=np.float64)
    for u in range(n_bonds):
        for v in range(n_bonds):
            phi_ed[u, v] = ed.pair_bond_corr(int(vmc.bond_a[u]), int(vmc.bond_b[u]), int(vmc.bond_a[v]), int(vmc.bond_b[v]))
    phi_diff = float(np.max(np.abs(phi_enum - phi_ed)))
    print(f"[TEST 4] Singlet bond pairing Phi_bond vs ED: max |diff| = {phi_diff:.2e}")
    assert phi_diff < 1e-12

    # TEST 5: Analytic SR gradient vs central finite differences across all signed-tied params
    grad_analytic = 2.0 * (EO_mean - E_enum * O_mean)
    theta0 = vmc.get_params()
    eps = 1e-6
    grad_fd = np.zeros_like(theta0)
    for k in range(len(theta0)):
        tp_v = theta0.copy(); tp_v[k] += eps; vmc.set_params(tp_v)
        p_plus = build_exact_psi_vector(vmc, ed); p_plus /= np.linalg.norm(p_plus)
        E_plus = float(np.sum(p_plus * ed.matvec(p_plus.ravel()).reshape(ed.d_up, ed.d_dn)))
        tm_v = theta0.copy(); tm_v[k] -= eps; vmc.set_params(tm_v)
        p_minus = build_exact_psi_vector(vmc, ed); p_minus /= np.linalg.norm(p_minus)
        E_minus = float(np.sum(p_minus * ed.matvec(p_minus.ravel()).reshape(ed.d_up, ed.d_dn)))
        grad_fd[k] = (E_plus - E_minus) / (2.0 * eps)
    vmc.set_params(theta0)
    g_diff = float(np.max(np.abs(grad_analytic - grad_fd)))
    print(f"[TEST 5] Analytic SR gradient vs finite diff ({len(theta0)} signed-tied params): max |diff| = {g_diff:.2e}")
    assert g_diff < 1e-8

    # TEST 6: Exact 1-step Lanczos moments <H>, <H^2>, <H^3>, <H^4>
    H2psi = ed.matvec(Hpsi.ravel()).reshape(ed.d_up, ed.d_dn)
    m1_ed = E_ed
    m2_ed = float(np.sum(Hpsi * Hpsi))
    m3_ed = float(np.sum(Hpsi * H2psi))
    m4_ed = float(np.sum(H2psi * H2psi))
    print(
        f"[TEST 6] Exact Lanczos Moments vs ED: "
        f"<H>={abs(E_enum-m1_ed):.2e}, <H^2>={abs(E2_enum-m2_ed):.2e} (H2_loc={abs(H2_enum-m2_ed):.2e}), "
        f"<H^3>={abs(H3_enum-m3_ed):.2e}, <H^4>={abs(H4_enum-m4_ed):.2e}"
    )
    assert abs(E2_enum - m2_ed) < 1e-11
    assert abs(H2_enum - m2_ed) < 1e-11
    assert abs(H3_enum - m3_ed) < 1e-10
    assert abs(H4_enum - m4_ed) < 1e-9

    # Exact E_L1 for MCMC comparison
    mu2 = m2_ed - m1_ed ** 2
    mu3 = m3_ed - 3 * m1_ed * m2_ed + 2 * (m1_ed ** 3)
    d_diag = mu3 / mu2
    E_L1_exact = m1_ed + 0.5 * (d_diag - math.sqrt(d_diag * d_diag + 4.0 * mu2))

    # TEST 7: MCMC unbiasedness on observables & 1-step Lanczos
    t0 = time.perf_counter()
    obs_mc = vmc.measure_observables(n_chains=16, n_samples_per_chain=800, burn_in_sweeps=25, thin_factor=1.5)
    t_obs = time.perf_counter() - t0
    e_z = abs(obs_mc["E_per_site"] - E_ed / N) / obs_mc["E_per_site_err"]
    s2_z = abs(obs_mc["S_total_sq"] - 0.0) / max(obs_mc["S_total_sq_err"], 1e-12)
    pd0_ed = obs_ed["P_d_by_r"][0.0]
    pd0_mc = obs_mc["P_d_by_r"]["0.0"]
    pd0_err = obs_mc["P_d_err_by_r"]["0.0"]
    pd0_z = abs(pd0_mc - pd0_ed) / pd0_err
    print(f"[TEST 7A] MCMC Observables (12.8k samples, {t_obs:.2f}s):")
    print(f"          E/N   = {obs_mc['E_per_site']:.6f} +/- {obs_mc['E_per_site_err']:.6f} vs exact {E_ed/N:.6f} ({e_z:.2f} sigma)")
    print(f"          <S^2> = {obs_mc['S_total_sq']:.6f} +/- {obs_mc['S_total_sq_err']:.6f} vs exact 0.000000 ({s2_z:.2f} sigma)")
    print(f"          Pd(0) = {pd0_mc:.6f} +/- {pd0_err:.6f} vs exact {pd0_ed:.6f} ({pd0_z:.2f} sigma)")
    assert e_z < 3.5 and s2_z < 3.5 and pd0_z < 3.5

    lres = vmc.compute_lanczos_1step(n_chains=16, n_samples_per_chain=300, burn_in_sweeps=20, thin_factor=1.2)
    l1_z = abs(lres["E_L1_per_site"] - E_L1_exact / N) / lres["E_L1_err"]
    print(f"[TEST 7B] MCMC 1-Step Lanczos ({lres['n_samples_total']} samples, {lres['elapsed']:.2f}s):")
    print(f"          E_L1/N = {lres['E_L1_per_site']:.6f} +/- {lres['E_L1_err']:.6f} vs exact {E_L1_exact/N:.6f} ({l1_z:.2f} sigma)")
    print(f"          mu2 chk = {lres['mu2_self_check_diff']:.4f} +/- {lres['mu2_self_check_err']:.4f}")
    assert l1_z < 3.5

    # TEST 8: Quick SR optimization test on 2x3 verifying variational principle
    evals, _ = ed.solve(k=1)
    E_exact_gs = evals[0] / N
    vmc.optimize(n_steps=25, n_chains=8, n_samples_per_chain=150, lr_start=0.10, lr_end=0.03, print_every=25)
    obs_opt = vmc.measure_observables(n_chains=16, n_samples_per_chain=300, compute_pairing=False)
    print(
        f"[TEST 8] SR Optimization on 2x3: E/N = {obs_opt['E_per_site']:.6f} +/- {obs_opt['E_per_site_err']:.6f} "
        f"(>= E_exact {E_exact_gs:.6f}), <S^2> = {obs_opt['S_total_sq']:.5f} +/- {obs_opt['S_total_sq_err']:.5f}"
    )
    assert obs_opt["E_per_site"] + 3 * obs_opt["E_per_site_err"] >= E_exact_gs
    assert obs_opt["E_per_site"] < E_ed / N - 0.1

    print("\nALL 8 SU(2) PFAFFIAN mVMC UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
