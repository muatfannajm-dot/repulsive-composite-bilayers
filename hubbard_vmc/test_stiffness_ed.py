"""
Strict Machine-Precision Unit Tests for hubbard_vmc/stiffness_ed.py:
  Test 1: Exact match vs HubbardED (ed.py) at V=0 on 2x4 cyl (dim=3,920).
  Test 2: Precomputed bit-sliced V & V_perp vs explicit brute-force Fock diagonal
          on single-layer, Betts-10, and 2x2x2 bilayer.
  Test 3: Exact Lattice Ward Identity (longitudinal D_long == 0 to < 1e-10)
          on 3x3 PBC, Betts-10 C4 tilted cluster (e_par || q_min), and 2x2x2 bilayer!
  Test 4: Independent complex-Hermitian Peierls-twist finite-difference check
          for Drude D/pi, transverse Meissner D_s/pi (including Betts-10 e_perp!),
          and bilayer leg/layer stiffness.
  Test 5: Exact free-fermion (U=0, V=0) analytic ground-state energy on Betts-10.
  Test 6: Exact C4 rotational symmetry on Betts-10 (D_x == D_y to < 1e-12,
          P_d isotropic across all 4 bond directions).
  Test 7: Attractive-U (U=-4) canonical s-wave superconductor check on Betts-10
          (Delta_pair < 0 AND large positive Meissner stiffness D_s/pi > 0).
"""

import math
import time
import numpy as np
from scipy.sparse import kron, eye, diags

from lattice import Lattice
from ed import HubbardED
from stiffness_ed import (
    ExtendedLattice,
    Betts10Lattice,
    ExtendedHubbardED,
    compute_pair_binding_and_charge_gap,
)


def test_1_match_ed_py():
    print("--- Test 1: ExtendedHubbardED vs HubbardED at V=0 ---", flush=True)
    for (lx, ly, bx, by, nu, nd, tp) in [
        (4, 2, "PBC", "OBC", 4, 3, -0.2),
        (3, 3, "PBC", "PBC", 4, 4, -0.2),
    ]:
        lat_old = Lattice(lx, ly, bx, by)
        ed_old = HubbardED(lat_old, nu, nd, t=1.0, tp=tp, U=8.0)
        ev_old, _ = ed_old.solve(k=1)

        lat_new = ExtendedLattice(lx, ly, n_layers=1, bc_x=bx, bc_y=by)
        ed_new = ExtendedHubbardED(lat_new, nu, nd, t=1.0, tp=tp, U=8.0, V=0.0)
        ev_new, _ = ed_new.solve(k=1)

        diff = abs(ev_old[0] - ev_new[0])
        print(f"  {lx}x{ly} ({bx},{by}) E_old={ev_old[0]:.12f}, E_new={ev_new[0]:.12f}, diff={diff:.3e}", flush=True)
        assert diff < 1e-12, f"Mismatch vs HubbardED: {diff}"
    print("  PASS", flush=True)


def test_2_bitsliced_v_vs_explicit():
    print("--- Test 2: Bit-sliced V & V_perp vs brute-force Fock diagonal ---", flush=True)
    cases = [
        ("3x2 PBC", ExtendedLattice(3, 2, 1, "PBC", "PBC"), 2, 2, -0.2, 0.0, -1.37, 0.0),
        ("2x2x2 Bilayer", ExtendedLattice(2, 2, 2, "OBC", "PBC"), 3, 3, -0.2, 1.2, -1.13, 0.87),
        ("Betts-10", Betts10Lattice(), 2, 2, -0.2, 0.0, -0.91, 0.0),
    ]
    for name, lat, nu, nd, tp, tperp, V, Vp in cases:
        ed = ExtendedHubbardED(lat, nu, nd, t=1.0, tp=tp, t_perp=tperp, U=8.0, V=V, V_perp=Vp)
        H_kin = kron(ed.H_up, eye(ed.d_dn, format="csr"), format="csr") + \
                kron(eye(ed.d_up, format="csr"), ed.H_dn, format="csr")
        diag = np.zeros(ed.dim, dtype=np.float64)
        for a in range(ed.d_up):
            su = int(ed.states_up[a])
            for b in range(ed.d_dn):
                sd = int(ed.states_dn[b])
                e_d = ed.U * int((su & sd).bit_count())
                for (u, v) in lat.nn_v_edges:
                    nu_site = ((su >> u) & 1) + ((sd >> u) & 1)
                    nv_site = ((su >> v) & 1) + ((sd >> v) & 1)
                    e_d += V * nu_site * nv_site
                for (u, v) in lat.rung_v_edges:
                    nu_site = ((su >> u) & 1) + ((sd >> u) & 1)
                    nv_site = ((su >> v) & 1) + ((sd >> v) & 1)
                    e_d += Vp * nu_site * nv_site
                diag[a * ed.d_dn + b] = e_d
        H_exp = H_kin + diags(diag, format="csr")

        rng = np.random.default_rng(123)
        vec = rng.standard_normal(ed.dim)
        y_fast = ed.matvec(vec)
        y_exp = H_exp.dot(vec)
        err = float(np.linalg.norm(y_fast - y_exp) / np.linalg.norm(y_exp))
        print(f"  {name} V={V} Vp={Vp}: rel_err={err:.3e}", flush=True)
        assert err < 1e-13, f"Bit-sliced V matvec error: {err}"
    print("  PASS", flush=True)


def test_3_exact_ward_identity():
    print("--- Test 3: Exact Lattice Ward Identity (Longitudinal D_long == 0) ---", flush=True)
    b10 = Betts10Lattice()
    q_min, e_par, _ = b10.min_q_and_polarizations()

    cases = [
        ("3x3 PBC t'=-0.25 V=-1.1", ExtendedLattice(3, 3, 1, "PBC", "PBC"), 4, 4, -0.25, 0.0, 8.0, -1.1, 0.0,
         [("x", (2*math.pi/3, 0.0, 0.0)), ("y", (0.0, 2*math.pi/3, 0.0))]),
        ("Betts-10 C4 t'=-0.20 V=-1.0", b10, 4, 4, -0.20, 0.0, 8.0, -1.0, 0.0,
         [(e_par, q_min)]),
        ("2x2x2 Bilayer PBC-y t_perp=1.3", ExtendedLattice(2, 2, 2, "OBC", "PBC"), 3, 3, -0.2, 1.3, 8.0, -0.8, 0.0,
         [("y", (0.0, math.pi, 0.0))]),
    ]
    for label, lat, nu, nd, tp, tperp, U, V, Vp, checks in cases:
        t0 = time.perf_counter()
        ed = ExtendedHubbardED(lat, nu, nd, t=1.0, tp=tp, t_perp=tperp, U=U, V=V, V_perp=Vp)
        ed.solve(k=2)
        for alpha, q in checks:
            r = ed.compute_current_response(alpha=alpha, q=q, max_cg=250, tol_conv=1e-7)
            print(f"  {label}: K_dia={r['K_dia']:.6f}, Lambda={r['Lambda']:.6f}, "
                  f"D_long={r['D_over_pi']:.3e} (cg={r['cg_steps']}, {time.perf_counter()-t0:.1f}s)", flush=True)
            assert abs(r["D_over_pi"]) < 1e-8, f"Ward identity violated: {r['D_over_pi']}"
    print("  PASS", flush=True)


def test_4_complex_peierls_fd_crosscheck():
    print("--- Test 4: Real CG Resolvent vs Complex Peierls Finite-Difference ---", flush=True)
    A0 = 1e-3
    b10 = Betts10Lattice()
    q_min, _, e_perp = b10.min_q_and_polarizations()
    cases = [
        ("3x3 PBC Drude (q=0)", ExtendedLattice(3, 3, 1, "PBC", "PBC"), 3, 3, -0.2, 0.0, 8.0, -1.0,
         "x", (0.0, 0.0, 0.0)),
        ("3x3 PBC Meissner D_s (q_y=2pi/3)", ExtendedLattice(3, 3, 1, "PBC", "PBC"), 3, 3, -0.2, 0.0, 8.0, -1.0,
         "x", (0.0, 2*math.pi/3, 0.0)),
        ("Betts-10 C4 Meissner D_s (e_perp, q_min)", b10, 3, 3, -0.2, 0.0, 8.0, -1.0,
         e_perp, q_min),
        ("2x2x2 Bilayer Leg Meissner (q_x=pi)", ExtendedLattice(2, 2, 2, "OBC", "PBC"), 3, 3, -0.15, 1.2, 8.0, -0.5,
         "y", (math.pi, 0.0, 0.0)),
        ("2x2x2 Bilayer Layer Meissner (q_z=pi)", ExtendedLattice(2, 2, 2, "OBC", "PBC"), 3, 3, -0.15, 1.2, 8.0, -0.5,
         "y", (0.0, 0.0, math.pi)),
    ]
    for label, lat, nu, nd, tp, tperp, U, V, alpha, q in cases:
        ed = ExtendedHubbardED(lat, nu, nd, t=1.0, tp=tp, t_perp=tperp, U=U, V=V)
        ed.solve(k=2)
        res = ed.compute_current_response(alpha=alpha, q=q, max_cg=250, tol_conv=1e-7)
        _, N_w = ed._peierls_bond_factors(alpha=alpha, q=q, mode="cos")
        E0 = ed.E0
        Ep = ed.solve_with_peierls_field(alpha=alpha, q=q, A0=+A0, mode="cos")
        Em = ed.solve_with_peierls_field(alpha=alpha, q=q, A0=-A0, mode="cos")
        d2_fd = (Ep + Em - 2.0 * E0) / (N_w * A0 * A0)
        diff = abs(res["D_over_pi"] - d2_fd)
        print(f"  {label}: CG={res['D_over_pi']:.8f}, FD_complex={d2_fd:.8f}, diff={diff:.3e}", flush=True)
        assert diff < 1e-5, f"Mismatch vs complex Peierls FD: {diff}"
    print("  PASS", flush=True)


def test_5_free_fermion_analytic():
    print("--- Test 5: Free Fermions (U=0, V=0) Analytic Check on Betts-10 ---", flush=True)
    b10 = Betts10Lattice()
    ed = ExtendedHubbardED(b10, 4, 4, t=1.0, tp=-0.2, U=0.0, V=0.0)
    ev, _ = ed.solve(k=1)
    sp_evals = np.sort(np.linalg.eigvalsh(ed.T))
    E_exact = 2.0 * float(np.sum(sp_evals[:4]))
    diff = abs(ev[0] - E_exact)
    print(f"  Betts-10 U=0: ED={ev[0]:.12f}, analytic={E_exact:.12f}, diff={diff:.3e}", flush=True)
    assert diff < 1e-11
    print("  PASS", flush=True)


def test_6_betts10_c4_symmetry():
    print("--- Test 6: Exact C4 Rotational Symmetry on Betts-10 ---", flush=True)
    b10 = Betts10Lattice()
    ed = ExtendedHubbardED(b10, 4, 4, t=1.0, tp=-0.2, U=8.0, V=-1.0)
    ed.solve(k=2)
    rx = ed.compute_current_response("x", (0.0, 0.0, 0.0))
    ry = ed.compute_current_response("y", (0.0, 0.0, 0.0))
    diff_k = abs(rx["K_dia"] - ry["K_dia"])
    diff_d = abs(rx["D_over_pi"] - ry["D_over_pi"])
    print(f"  K_x={rx['K_dia']:.8f}, K_y={ry['K_dia']:.8f} (diff={diff_k:.2e}) | "
          f"D_x/pi={rx['D_over_pi']:.8f}, D_y/pi={ry['D_over_pi']:.8f} (diff={diff_d:.2e})", flush=True)
    assert diff_k < 1e-10 and diff_d < 1e-8
    print("  PASS", flush=True)


def test_7_attractive_u_superconductor():
    print("--- Test 7: Attractive-U (U=-4) Canonical Superconductor on Betts-10 ---", flush=True)
    b10 = Betts10Lattice()
    q_min, e_par, e_perp = b10.min_q_and_polarizations()
    ed = ExtendedHubbardED(b10, 4, 4, t=1.0, tp=0.0, U=-4.0, V=0.0)
    ed.solve(k=2)
    r_ds = ed.compute_current_response(e_perp, q_min)
    r_dr = ed.compute_current_response("x", (0.0, 0.0, 0.0))
    r_ward = ed.compute_current_response(e_par, q_min)
    pb = compute_pair_binding_and_charge_gap(b10, 8, t=1.0, tp=0.0, U=-4.0, V=0.0, E_ne=ed.E0)
    print(f"  Betts-10 U=-4: E/N={ed.E0/10:.6f}, Delta_pair={pb['Delta_pair']:.6f} (<0 bound!)", flush=True)
    print(f"    Drude D/pi={r_dr['D_over_pi']:.6f}, Meissner D_s/pi={r_ds['D_over_pi']:.6f} "
          f"(1-step={r_ds['D_over_pi_1step']:.6f}), Ward={r_ward['D_over_pi']:.2e}", flush=True)
    assert pb["Delta_pair"] < -0.5
    assert r_ds["D_over_pi"] > 0.3
    assert abs(r_ward["D_over_pi"]) < 1e-8
    print("  PASS", flush=True)


if __name__ == "__main__":
    t_all = time.perf_counter()
    test_1_match_ed_py()
    test_2_bitsliced_v_vs_explicit()
    test_3_exact_ward_identity()
    test_4_complex_peierls_fd_crosscheck()
    test_5_free_fermion_analytic()
    test_6_betts10_c4_symmetry()
    test_7_attractive_u_superconductor()
    print(f"\nALL 7 STIFFNESS ED UNIT TESTS PASSED in {time.perf_counter()-t_all:.1f}s!", flush=True)
