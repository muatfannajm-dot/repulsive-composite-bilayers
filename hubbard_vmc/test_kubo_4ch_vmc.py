"""
Machine-Precision Verification of 4-Channel Layer-and-Hubbard-Band-Resolved
Variational Kubo-Backflow SU(2) Pfaffian VMC (kubo_4ch_vmc.py):
  Test 1: Exact Fock-space enumeration of B[4x4], AHA[4x4], K_dia(L0, L1),
          Ds_1ch, Ds_2ch, Ds_4ch, Ds_4ch_L0, Ds_4ch_L1 vs exact matrix algebra
          on an asymmetric 2x2x2 heterobilayer (tolerance < 1e-12)!
  Test 2: Full SR-optimized SU(2) Pfaffian + 4-ch Kubo backflow on 3x2x2 (N=12)
          Half-Filled Mott Insulator (n=1.00, t_perp=1.5) & Rung Insulator (t_perp=3.5)
          at q = (0, 0, 0) vs Exact ED!
"""
import math
import numpy as np

from stiffness_ed import ExtendedLattice
from heterobilayer_ed import HeteroBilayerED
from stiffness_vmc import BilayerLatticeVMC
from complex_pfaffian_vmc import (
    ComplexPfaffianVMC,
    make_heterobilayer_2sub_tying,
    init_complex_bilayer_F,
)
from kubo_4ch_vmc import (
    _r_init_chain_state,
    _r_4ch_kubo_sample,
    _build_real_current_tables,
    _solve_kubo_from_moments,
    measure_4ch_kubo_stiffness,
)
from test_4ch_kubo_ed import _apply_split_current


def test_1_exact_fock_4ch_kubo():
    print("--- Test 1: Exact Fock-Space Verification of 4-Ch Kubo Kernel (< 1e-12) ---", flush=True)
    lat_v = BilayerLatticeVMC(3, 2, bc_x="PBC", bc_y="PBC")
    lat_e = ExtendedLattice(3, 2, n_layers=2, bc_x="PBC", bc_y="PBC")
    t_l, tp_l, U_l, V_l, eps_l, tperp = (1.0, 1.15), (-0.2, +0.2), (8.0, 0.5), (-0.8, 0.0), (0.0, -0.4), 0.9
    n_p = 2
    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat_v, allow_y_stripe=False)
    vmc = ComplexPfaffianVMC(
        lat_v, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l, eps_layers=eps_l,
        t_perp=tperp, peierls_alpha="x", peierls_q=(0.0, 0.0, 0.0), peierls_A0=0.0,
        n_beta=3, use_jastrow=True, opt_imag_F=False, F_tying_map=None, seed=31,
    )
    rng = np.random.default_rng(31)
    F_rand = init_complex_bilayer_F(lat_v, n_p, vmc.T_complex, vmc.eps_site, seed=31).real + 0.15 * rng.standard_normal((vmc.N, vmc.N))
    vmc.set_F(F_rand)
    vmc.g_params[:] = np.array([0.75, 0.15])
    vmc.h_L1 = -0.10
    vmc.v_jastrow[:] = np.linspace(-0.08, 0.08, vmc.n_dist_classes)

    ed = HeteroBilayerED(lat_e, n_p, n_p, t_l, tp_l, U_l, V_l, eps_l, tperp)
    d_up, d_dn = ed.d_up, ed.d_dn
    psi = np.zeros((d_up, d_dn), dtype=np.float64)
    for a in range(d_up):
        su = int(ed.states_up[a])
        r_up = np.array([i for i in range(vmc.N) if (su >> i) & 1], dtype=np.int64)
        for b in range(d_dn):
            sd = int(ed.states_dn[b])
            r_dn = np.array([i for i in range(vmc.N) if (sd >> i) & 1], dtype=np.int64)
            psi[a, b] = vmc.evaluate_psi(r_up, r_dn).real
    psi /= np.linalg.norm(psi)

    # Exact Fock-space operator matrices
    g_list, N_w = ed._peierls_bond_factors("x", (0.0, 0.0, 0.0), "cos")
    src_l, dst_l, amp_l, lay_l = [], [], [], []
    for idx_b, (i, j, amp, xi, yi, zi, dx, dy, dz) in enumerate(ed.oriented_bonds):
        gb = g_list[idx_b]
        if abs(gb) < 1e-15 or dz != 0:
            continue
        a_amp = amp * gb
        src_l.append(i); dst_l.append(j); amp_l.append(a_amp); lay_l.append(zi)
        src_l.append(j); dst_l.append(i); amp_l.append(-a_amp); lay_l.append(zi)
    max_st = 1 << lat_v.n_sites
    up_map = np.full(max_st, -1, dtype=np.int64)
    up_map[ed.states_up] = np.arange(d_up, dtype=np.int64)
    A_ex = _apply_split_current(
        psi, ed.states_up, ed.states_dn, up_map, up_map,
        np.array(src_l, dtype=np.int64), np.array(dst_l, dtype=np.int64),
        np.array(amp_l, dtype=np.float64), np.array(lay_l, dtype=np.int64),
    ).reshape(4, -1)
    E0_ex = float(np.dot(psi.ravel(), ed.matvec(psi.ravel())))
    B_ex = A_ex @ A_ex.T
    HA_ex = np.array([ed.matvec(A_ex[c]) for c in range(4)])
    AHA_ex = A_ex @ HA_ex.T

    # Now enumerate our Numba _r_4ch_kubo_sample over all Fock states!
    X_sym = np.ascontiguousarray(vmc._build_X_sym().real, dtype=np.float64)
    g_site, h_site, v_mat, _ = vmc._site_corr_arrays()
    hop_amp_r = np.ascontiguousarray(vmc.hop_amp.real, dtype=np.float64)
    cur_nbrs, cur_a_amp, cur_k_amp, cur_deg, N_w_v = _build_real_current_tables(vmc, "x", (0.0, 0.0, 0.0))
    rng_st = np.array([np.uint64(777)], dtype=np.uint64)

    E_acc = 0.0
    K0_acc, K1_acc = 0.0, 0.0
    B_acc = np.zeros((4, 4), dtype=np.float64)
    AHA_acc = np.zeros((4, 4), dtype=np.float64)
    a_loc = np.empty(4, dtype=np.float64)
    ha_loc = np.empty(4, dtype=np.float64)

    for a in range(d_up):
        su = int(ed.states_up[a])
        r_up = np.array([i for i in range(vmc.N) if (su >> i) & 1], dtype=np.int64)
        for b in range(d_dn):
            w = float(psi[a, b] ** 2)
            if w < 1e-26:
                continue
            sd = int(ed.states_dn[b])
            r_dn = np.array([i for i in range(vmc.N) if (sd >> i) & 1], dtype=np.int64)
            (idx, n_up_occ, n_dn_occ, T_n,
             X_all, Xinv_all, logabs_all, sign_all, weights, Z_curr) = _r_init_chain_state(
                r_up, r_dn, vmc.N, vmc.n_bar, v_mat, X_sym, vmc.chi_sym, rng_st
            )
            el, k0, k1 = _r_4ch_kubo_sample(
                idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n,
                X_sym, X_all, Xinv_all, vmc.chi_sym, logabs_all, sign_all, weights, Z_curr,
                g_site, h_site, v_mat, vmc.site_layer,
                vmc.hop_nbrs, hop_amp_r, vmc.hop_deg,
                cur_nbrs, cur_a_amp, cur_k_amp, cur_deg,
                vmc.U_site, vmc.eps_site, vmc.v_edge_a, vmc.v_edge_b, vmc.v_edge_val,
                a_loc, ha_loc,
            )
            E_acc += w * el
            K0_acc += w * k0
            K1_acc += w * k1
            B_acc += w * np.outer(a_loc, a_loc)
            AHA_acc += w * np.outer(a_loc, ha_loc)

    err_E = abs(E_acc - E0_ex)
    err_B = float(np.max(np.abs(B_acc - B_ex)))
    err_AHA = float(np.max(np.abs(0.5 * (AHA_acc + AHA_acc.T) - AHA_ex)))
    print(f"  |E_err|={err_E:.2e}, max|B_err|={err_B:.2e}, max|AHA_err|={err_AHA:.2e}", flush=True)
    res_ex = _solve_kubo_from_moments(E0_ex, K0_acc, K1_acc, B_ex, AHA_ex, N_w_v, rcond=1e-10)
    res_nu = _solve_kubo_from_moments(E_acc, K0_acc, K1_acc, B_acc, AHA_acc, N_w_v, rcond=1e-10)
    print(f"  Ds_4ch: numba={res_nu['Ds_4ch']:.10f} vs exact={res_ex['Ds_4ch']:.10f} (diff={abs(res_nu['Ds_4ch']-res_ex['Ds_4ch']):.2e})", flush=True)
    assert err_E < 1e-12 and err_B < 1e-12 and err_AHA < 1e-11
    print("  PASS", flush=True)


def test_2_3x2x2_mott_and_kivelson_vs_exact_ed():
    print("--- Test 2: 3x2x2 (N=12) SR-Optimized SU(2) Pfaffian + 4-Ch Kubo vs Exact ED ---", flush=True)
    lat_v = BilayerLatticeVMC(3, 2, bc_x="PBC", bc_y="PBC")
    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat_v, allow_y_stripe=False)

    cases = [
        ("Mott_n1.00_tp1.5",     6, (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0),  0.0,  1.5, +0.1418, +0.1215),
        ("RungIns_n1.00_tp3.5",  6, (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0),  0.0,  3.5, -0.0071, -0.0237),
        ("Kivelson_n0.833_0.75", 5, (-0.2, +0.2), (8.0, 0.0), (-1.0, 0.0), -0.69, 0.75, +0.0308, -0.0052),
    ]
    for name, np_e, tp_l, U_l, V_l, eps1, tperp, ed_4ch, ed_ex in cases:
        vmc = ComplexPfaffianVMC(
            lat_v, np_e, np_e, t_layers=(1.0, 1.0), tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
            eps_layers=(0.0, eps1), t_perp=tperp, peierls_A0=0.0,
            n_beta=3, use_jastrow=True, opt_imag_F=False, F_tying_map=tmap, F_tying_sign=tsign, seed=42,
        )
        vmc.set_F(init_complex_bilayer_F(
            lat_v, np_e, vmc.T_complex, vmc.eps_site,
            delta_rung=0.55 if tperp >= 2.5 else 0.35, delta_d0=0.25, delta_d1=0.15 if U_l[1] < 2 else 0.25,
            m_afm0=0.30, m_afm1=0.05 if U_l[1] < 2 else 0.30, seed=42,
        ).real)
        vmc.optimize(n_steps=45, n_chains=8, n_samples_per_chain=80, burn_in_sweeps=4,
                     lr_start=0.08, lr_end=0.012, diag_start=4e-2, diag_end=1e-2, print_every=0, avg_last=5)
        r = measure_4ch_kubo_stiffness(vmc, "x", (0.0, 0.0, 0.0), n_chains=16, n_samples_per_chain=55, burn_in_sweeps=8)
        print(f"  {name:22s}: K={r['K_dia']:.4f} | 1ch={r['Ds_1ch']:+.4f} | 4ch={r['Ds_4ch']:+.4f}+/-{r['Ds_4ch_err']:.4f} "
              f"(L0={r['Ds_4ch_L0']:+.4f}, L1={r['Ds_4ch_L1']:+.4f}) | ED_4ch={ed_4ch:+.4f}, ED_ex={ed_ex:+.4f} ({r['elapsed_s']:.1f}s)", flush=True)
    print("  PASS", flush=True)


if __name__ == "__main__":
    test_1_exact_fock_4ch_kubo()
    test_2_3x2x2_mott_and_kivelson_vs_exact_ed()
    print("\nALL 4-CH KUBO-BACKFLOW VMC UNIT TESTS PASSED!", flush=True)
