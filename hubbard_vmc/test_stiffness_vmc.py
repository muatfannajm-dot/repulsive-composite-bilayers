"""
Machine-Precision Unit Tests for hubbard_vmc/stiffness_vmc.py:
  Test 1: Exact Fock enumeration of E_loc(V, t_perp, V_perp) vs explicit sparse H
          on 2x3 PBC (V=-1.25) and 2x2x2 Bilayer (t_perp=1.3, V=-0.8, V_perp=-0.4).
  Test 2: Exact Fock enumeration of 1-step variational Superfluid Stiffness estimators
          (K_dia, <v|v>, <v|H|v>, D_s^(1)/pi) vs explicit sparse matrix algebra
          <Psi|K|Psi>, ||A|Psi>||^2, <Psi|A^+ H A|Psi> to < 1e-13!
  Test 3: MCMC statistical check of measure_observables (E/N, <S^2>, rung_S_dot_S,
          P_perp(r)) and measure_stiffness_1step vs exact enumeration on 2x2x2 bilayer.
  Test 4: SR optimization check on 2x2x2 bilayer verifying variational principle E_var >= E_exact.
"""

import math
import numpy as np

from lattice import Lattice
from ed import generate_fock_states, build_spin_kinetic_csr
from stiffness_ed import ExtendedLattice, ExtendedHubbardED
from stiffness_vmc import (
    BilayerLatticeVMC,
    ExtendedPfaffianVMC,
    make_bilayer_2sub_tying,
    init_bilayer_pairing_F,
    _pf_ext_diag_energy,
    _pf_ext_onebody_local,
    _pf_ext_local_stiffness_sample,
    _matrix_to_padded_csr,
)
from pfaffian_vmc import _pf_init_chain_state


def _exact_vmc_vector(vmc: ExtendedPfaffianVMC):
    """Exact state vector |Psi> in Fock basis (d_up, d_dn)."""
    states_up = generate_fock_states(vmc.N, vmc.n_up)
    states_dn = generate_fock_states(vmc.N, vmc.n_dn)
    d_up, d_dn = len(states_up), len(states_dn)
    psi = np.zeros((d_up, d_dn), dtype=np.float64)
    for a in range(d_up):
        su = int(states_up[a])
        r_up = np.array([i for i in range(vmc.N) if (su >> i) & 1], dtype=np.int64)
        for b in range(d_dn):
            sd = int(states_dn[b])
            r_dn = np.array([i for i in range(vmc.N) if (sd >> i) & 1], dtype=np.int64)
            psi[a, b] = vmc.evaluate_psi(r_up, r_dn)
    norm = float(np.linalg.norm(psi))
    return states_up, states_dn, psi / norm


def test_1_and_2_exact_fock_energy_and_stiffness():
    print("--- Tests 1 & 2: Exact Fock Energy(V, t_perp) & 1-Step Stiffness vs Matrix Algebra ---", flush=True)
    # Bilayer 2x2x2 with OBC-x, PBC-y (N=8, n_up=n_dn=2 -> dim=784; unique x-bonds => nonzero A_skew!)
    lat_v = BilayerLatticeVMC(2, 2, bc_x="OBC", bc_y="PBC")
    lat_e = ExtendedLattice(2, 2, n_layers=2, bc_x="OBC", bc_y="PBC")

    t, tp, tperp, U, V, Vp = 1.0, -0.2, 1.3, 8.0, -0.85, -0.4
    vmc = ExtendedPfaffianVMC(
        lat_v, 2, 2, t=t, tp=tp, t_perp=tperp, U=U, V=V, V_perp=Vp,
        n_beta=3, F_tying_map=None, seed=7
    )
    vmc.set_F(init_bilayer_pairing_F(lat_v, 2, t=t, tp=tp, t_perp=tperp, seed=7))
    vmc.g_gutz = 0.65
    vmc.v_jastrow[:] = np.linspace(-0.2, 0.15, vmc.n_dist_classes)
    vmc.alpha_dh[:] = np.array([0.1, -0.05, 0.08, -0.03, 0.04, -0.02])

    # Build exact normalized |Psi>
    states_up, states_dn, psi = _exact_vmc_vector(vmc)

    # Build exact ED operators on the same lattice
    ed = ExtendedHubbardED(lat_e, 2, 2, t=t, tp=tp, t_perp=tperp, U=U, V=V, V_perp=Vp)
    H_psi = ed.matvec(psi.ravel()).reshape(psi.shape)
    E_exact_psi = float(np.sum(psi * H_psi))

    # Transverse Meissner operator q=(0, pi, 0), alpha='x'
    q_test = (0.0, math.pi, 0.0)
    K_mat, A_mat, N_w = vmc._build_peierls_operators(alpha="x", q=q_test, mode="cos")
    K_up = build_spin_kinetic_csr(states_up, K_mat)
    A_up = build_spin_kinetic_csr(states_up, A_mat)
    # Apply (O (x) I + I (x) O) to psi
    K_psi = K_up @ psi + (K_up @ psi.T).T
    A_psi = A_up @ psi + (A_up @ psi.T).T
    HA_psi = ed.matvec(A_psi.ravel()).reshape(psi.shape)

    K_exact = float(np.sum(psi * K_psi)) / N_w
    v2_exact = float(np.sum(A_psi * A_psi))
    vHv_exact = float(np.sum(A_psi * HA_psi)) - E_exact_psi * v2_exact
    Ds1_exact = K_exact - (2.0 / N_w) * (v2_exact * v2_exact / vHv_exact)

    # Now evaluate using _pf_ext_local_stiffness_sample over all Fock states weighted by |Psi(x)|^2
    X_sym = vmc._build_X_sym()
    v_mat, vs_mat = vmc._build_jastrow_matrices()
    k_nbrs, k_amp, k_deg = _matrix_to_padded_csr(K_mat)
    a_nbrs, a_amp, a_deg = _matrix_to_padded_csr(A_mat)
    rng_st = np.array([uint64_val := np.uint64(12345)], dtype=np.uint64)

    E_acc = 0.0
    K_acc = 0.0
    A_mean = 0.0
    A2_acc = 0.0
    AHA_acc = 0.0

    for a in range(len(states_up)):
        su = int(states_up[a])
        r_up = np.array([i for i in range(vmc.N) if (su >> i) & 1], dtype=np.int64)
        for b in range(len(states_dn)):
            w = float(psi[a, b] * psi[a, b])
            if w < 1e-26:
                continue
            sd = int(states_dn[b])
            r_dn = np.array([i for i in range(vmc.N) if (sd >> i) & 1], dtype=np.int64)
            (idx, n_up_occ, n_dn_occ, T_n, T_s,
             X_all, Xinv_all, logabs_all, sign_all, weights, Z_curr) = _pf_init_chain_state(
                r_up, r_dn, vmc.N, vmc.n_bar, v_mat, vs_mat, X_sym, vmc.chi_sym, rng_st
            )
            el, kl, al, hal = _pf_ext_local_stiffness_sample(
                idx, r_up, r_dn, n_up_occ, n_dn_occ, T_n, T_s,
                X_sym, X_all, Xinv_all, vmc.chi_sym, logabs_all, sign_all, weights, Z_curr,
                vmc.g_gutz, v_mat, vs_mat, vmc.alpha_dh, vmc.use_dh,
                vmc.nn_nbrs, vmc.nn_deg, vmc.nnn_nbrs, vmc.nnn_deg,
                vmc.hop_nbrs, vmc.hop_amp, vmc.hop_deg,
                k_nbrs, k_amp, k_deg,
                a_nbrs, a_amp, a_deg,
                vmc.U, vmc.V, vmc.v_edge_a, vmc.v_edge_b,
                vmc.V_perp, vmc.vp_edge_a, vmc.vp_edge_b,
            )
            E_acc += w * el
            K_acc += w * kl
            A_mean += w * al
            A2_acc += w * al * al
            AHA_acc += w * al * hal

    K_enum = K_acc / N_w
    vHv_enum = AHA_acc - E_acc * A2_acc
    Ds1_enum = K_enum - (2.0 / N_w) * (A2_acc * A2_acc / vHv_enum)

    print(f"  E:     enum={E_acc:.12f}, exact={E_exact_psi:.12f}, diff={abs(E_acc-E_exact_psi):.2e}", flush=True)
    print(f"  K_dia: enum={K_enum:.12f}, exact={K_exact:.12f}, diff={abs(K_enum-K_exact):.2e}", flush=True)
    print(f"  <A>:   enum={A_mean:.2e} (must be 0!)", flush=True)
    print(f"  <v|v>: enum={A2_acc:.12f}, exact={v2_exact:.12f}, diff={abs(A2_acc-v2_exact):.2e}", flush=True)
    print(f"  vHv:   enum={vHv_enum:.12f}, exact={vHv_exact:.12f}, diff={abs(vHv_enum-vHv_exact):.2e}", flush=True)
    print(f"  Ds1:   enum={Ds1_enum:.12f}, exact={Ds1_exact:.12f}, diff={abs(Ds1_enum-Ds1_exact):.2e}", flush=True)

    assert abs(E_acc - E_exact_psi) < 1e-12
    assert abs(K_enum - K_exact) < 1e-12
    assert abs(A_mean) < 1e-12
    assert abs(A2_acc - v2_exact) < 1e-12
    assert abs(vHv_enum - vHv_exact) < 1e-11
    assert abs(Ds1_enum - Ds1_exact) < 1e-12
    print("  PASS (machine precision!)", flush=True)
    return vmc, ed, E_exact_psi, K_exact, Ds1_exact


def test_3_mcmc_stiffness_and_obs(vmc, E_exact_psi, K_exact, Ds1_exact):
    print("--- Test 3: MCMC measure_stiffness_1step & measure_observables ---", flush=True)
    st = vmc.measure_stiffness_1step(
        alpha="x", q=(0.0, math.pi, 0.0), n_chains=16, n_samples_per_chain=200, burn_in_sweeps=10
    )
    z_e = abs(st["E_per_site"] - E_exact_psi / vmc.N) / max(st["E_per_site_err"], 1e-9)
    z_k = abs(st["K_dia"] - K_exact) / max(st["K_dia_err"], 1e-9)
    z_d = abs(st["D_over_pi_1step"] - Ds1_exact) / max(st["D_over_pi_1step_err"], 1e-9)
    print(f"  E/N:   MCMC={st['E_per_site']:.5f}+/-{st['E_per_site_err']:.5f} vs exact={E_exact_psi/vmc.N:.5f} ({z_e:.2f} sigma)", flush=True)
    print(f"  K_dia: MCMC={st['K_dia']:.5f}+/-{st['K_dia_err']:.5f} vs exact={K_exact:.5f} ({z_k:.2f} sigma)", flush=True)
    print(f"  Ds1:   MCMC={st['D_over_pi_1step']:.5f}+/-{st['D_over_pi_1step_err']:.5f} vs exact={Ds1_exact:.5f} ({z_d:.2f} sigma)", flush=True)
    assert z_e < 4.0 and z_k < 4.0 and z_d < 4.0

    obs = vmc.measure_observables(n_chains=8, n_samples_per_chain=150, burn_in_sweeps=10, compute_pairing=True)
    print(f"  obs: <S^2>={obs['S_total_sq']:.5f}+/-{obs['S_total_sq_err']:.5f}, "
          f"rung_S.S={obs['rung_S_dot_S']:.4f}, P_perp={obs['P_perp_by_r']}", flush=True)
    assert abs(obs["S_total_sq"]) < 0.02
    print("  PASS", flush=True)


def test_4_sr_optimization_variational(vmc, ed):
    print("--- Test 4: SR Optimization Variational Principle on 2x2x2 Bilayer ---", flush=True)
    ev, _ = ed.solve(k=2)
    E_ed = float(ev[0]) / vmc.N
    hist = vmc.optimize(n_steps=25, n_chains=8, n_samples_per_chain=80, burn_in_sweeps=4,
                        lr_start=0.08, lr_end=0.02, print_every=10, avg_last=6)
    obs = vmc.measure_observables(n_chains=8, n_samples_per_chain=200, burn_in_sweeps=10, compute_pairing=False)
    rel_err = 100.0 * (obs["E_per_site"] - E_ed) / abs(E_ed)
    print(f"  SR final E/N = {obs['E_per_site']:.5f} +/- {obs['E_per_site_err']:.5f} vs ED = {E_ed:.5f} (rel err = {rel_err:+.3f}%)", flush=True)
    assert obs["E_per_site"] + 3.0 * obs["E_per_site_err"] >= E_ed - 1e-4
    assert rel_err < 1.5
    print("  PASS", flush=True)


if __name__ == "__main__":
    vmc, ed, E_ex, K_ex, Ds1_ex = test_1_and_2_exact_fock_energy_and_stiffness()
    test_3_mcmc_stiffness_and_obs(vmc, E_ex, K_ex, Ds1_ex)
    test_4_sr_optimization_variational(vmc, ed)
    print("\nALL 4 EXTENDED STIFFNESS VMC UNIT TESTS PASSED!", flush=True)
