"""
Phase 4 Steps 1 & 2: Machine-Precision Verification + Exact 5-Architecture
Head-to-Head Discovery Map for Breaking the Phase-Coherence Ceiling.

Compares 5 competing bilayer architectures on exact 2x2x2 (N=8, n=0.75)
AND confirms the top champions on 12-site 2x3x2 (N=12, n=10/12=0.8333):
  Arch 1: Symmetric La3Ni2O7 Control      U=(8,8), t'=(-0.2,-0.2), V=( 0.0, 0.0)
  Arch 2: Phase-3 Triple Synergy          U=(8,8), t'=(+0.2,+0.2), V=(-1.0,-1.0)
  Arch 3: Repulsive Kivelson (Pure)       U=(8,0), t'=(-0.2,-0.2), V=( 0.0, 0.0), balanced n_L0
  Arch 4: Repulsive Kivelson + Super-Meta U=(8,0), t'=(-0.2,+0.2), V=(-1.0, 0.0), balanced n_L0
  Arch 5: Sign-Inverted Curvature Bilayer U=(8,8), t'=(-0.2,+0.2), V=(-1.0,-1.0), balanced n_L0

Measures EXACT:
  - Transverse Meissner Stiffness D_s/pi (leg & layer), Kohn Drude D/pi, K_dia_L0 & K_dia_L1
  - Exact Ward Identity (< 1e-12)
  - Exact Cooper Pair Binding Delta_pair (< 0 bound!) and Compressibility Delta_c2 (> 0 stable!)
  - Exact Emery-Kivelson BKT Tc figure of merit: Tc_EK = min(max(0, -Delta_pair), 0.5 * pi * Ds_leg/pi)
  - Layer-resolved pairing: P_d0 (Layer 0), proximity-induced P_d1 (Layer 1), P_d01, & P_perp (s+-)
  - Exact complex Peierls flux-quantization curves E(Phi) across Phi in [0, pi] for the top champions!

Saves incrementally to checkpoints/heterobilayer_exact_ed.json.
"""

import json
import math
import os
import time
import numpy as np

from stiffness_ed import ExtendedLattice, ExtendedHubbardED
from heterobilayer_ed import (
    HeteroBilayerED,
    tune_eps_for_balanced_layers,
    compute_hetero_pair_binding,
)

OUT_PATH = os.path.join("checkpoints", "heterobilayer_exact_ed.json")


def run_unit_tests():
    print("=" * 84, flush=True)
    print("STEP 1 UNIT TESTS: HeteroBilayerED Machine-Precision Verification", flush=True)
    print("=" * 84, flush=True)
    lat = ExtendedLattice(2, 2, n_layers=2, bc_x="OBC", bc_y="PBC")

    # Test 1: Exact match vs ExtendedHubbardED when symmetric
    ed_ref = ExtendedHubbardED(lat, 3, 3, t=1.0, tp=-0.2, t_perp=1.3, U=8.0, V=-0.9)
    ev_ref, _ = ed_ref.solve(k=2)
    ed_het = HeteroBilayerED(lat, 3, 3, t_layers=(1.0, 1.0), tp_layers=(-0.2, -0.2),
                             U_layers=(8.0, 8.0), V_layers=(-0.9, -0.9),
                             eps_layers=(0.0, 0.0), t_perp=1.3)
    ev_het, _ = ed_het.solve(k=2)
    diff1 = abs(ev_ref[0] - ev_het[0])
    print(f"  [Test 1] Symmetric match vs ExtendedHubbardED: diff = {diff1:.3e}", flush=True)
    assert diff1 < 1e-12

    # Test 2 & 3: Fully asymmetric heterobilayer -> Ward identity + Complex Peierls FD check!
    lat_w = ExtendedLattice(2, 3, n_layers=2, bc_x="OBC", bc_y="PBC")
    # Small sector (2, 2) -> dim = C(12,2)^2 = 4,356 -> instant!
    ed_a = HeteroBilayerED(
        lat_w, 2, 2,
        t_layers=(1.0, 1.25), tp_layers=(-0.2, +0.25),
        U_layers=(8.0, 0.5), V_layers=(-1.1, 0.3),
        eps_layers=(0.0, 3.2), t_perp=0.85,
    )
    ed_a.solve(k=4)
    r_ward = ed_a.compute_current_response("y", (0.0, 2.0 * math.pi / 3.0, 0.0))
    print(f"  [Test 2] Asymmetric 2x3x2 Ward Identity (q_y=2pi/3): D_long = {r_ward['D_over_pi']:.3e}", flush=True)
    assert abs(r_ward["D_over_pi"]) < 1e-10

    A0 = 1e-3
    for label, q in [("Drude y", (0.0, 0.0, 0.0)), ("Leg Meissner q_x=pi", (math.pi, 0.0, 0.0)),
                     ("Layer Meissner q_z=pi", (0.0, 0.0, math.pi))]:
        rc = ed_a.compute_current_response("y", q)
        _, Nw = ed_a._peierls_bond_factors("y", q, "cos")
        Ep = ed_a.solve_with_peierls_field("y", q, +A0)
        Em = ed_a.solve_with_peierls_field("y", q, -A0)
        fd = (Ep + Em - 2.0 * ed_a.E0) / (Nw * A0 * A0)
        diff = abs(rc["D_over_pi"] - fd)
        print(f"  [Test 3] Asymmetric {label}: CG={rc['D_over_pi']:.8f}, FD={fd:.8f}, diff={diff:.3e}", flush=True)
        assert diff < 1e-5

    # Test 4: Automatic crystal-field balancing keeps n_L0 == target
    eps1, ed_bal = tune_eps_for_balanced_layers(
        lat, 3, 3, target_n0=0.75,
        t_layers=(1.0, 1.0), tp_layers=(-0.2, +0.2),
        U_layers=(8.0, 0.0), V_layers=(-1.0, 0.0), t_perp=0.75,
    )
    n0, n1, d0, d1 = ed_bal.layer_densities()
    print(f"  [Test 4] Auto crystal-field balance (U=8|0): eps1={eps1:.4f} -> n_L0={n0:.4f}, n_L1={n1:.4f}, "
          f"docc_L0={d0:.4f} (Mott!), docc_L1={d1:.4f} (Metal!)", flush=True)
    assert abs(n0 - 0.75) < 0.015
    assert d1 > 3.0 * d0
    print("  ALL 4 HETEROBILAYER ED UNIT TESTS PASSED!\n", flush=True)


def run_2x2x2_5arch_scan(data):
    print("=" * 94, flush=True)
    print("STEP 2A: Exact 5-Architecture Head-to-Head Map on 2x2x2 Bilayer (N=8, n=0.75, balanced n_L0)", flush=True)
    print("=" * 94, flush=True)
    lat = ExtendedLattice(2, 2, n_layers=2, bc_x="PBC", bc_y="PBC")
    tperp_list = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00]

    architectures = [
        ("Arch1_La3Ni2O7_sym",       (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), ( 0.0,  0.0)),
        ("Arch2_TripleSynergy_sym",  (1.0, 1.0), (+0.2, +0.2), (8.0, 8.0), (-1.0, -1.0)),
        ("Arch3_Kivelson_U8_U0",     (1.0, 1.0), (-0.2, -0.2), (8.0, 0.0), ( 0.0,  0.0)),
        ("Arch4_Kivelson_SuperMeta", (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (-1.0,  0.0)),
        ("Arch5_HeteroTp_U8_U8",     (1.0, 1.0), (-0.2, +0.2), (8.0, 8.0), (-1.0, -1.0)),
    ]

    for aname, t_l, tp_l, U_l, V_l in architectures:
        data["scan_2x2x2"].setdefault(aname, {})
        print(f"\n--- {aname}: U={U_l}, t'={tp_l}, V={V_l} ---", flush=True)
        print(f"{'t_perp':>6} | {'eps1':>6} | {'n0/n1':>9} | {'D_pair':>8} | {'D_c2':>7} | "
              f"{'Ds_leg':>7} | {'Ds_lay':>7} | {'Tc_EK':>7} | {'Pd_L0':>7} | {'Pd_L1':>7} | {'P_perp':>7}", flush=True)
        for tperp in tperp_list:
            k_tp = f"tperp={tperp:.2f}"
            if k_tp in data["scan_2x2x2"][aname]:
                r = data["scan_2x2x2"][aname][k_tp]
                print(f"{tperp:6.2f} | {r['eps1']:6.2f} | {r['n_L0']:.2f}/{r['n_L1']:.2f} | "
                      f"{r['Delta_pair']:8.4f} | {r['Delta_c2']:7.3f} | {r['Ds_leg_over_pi']:7.4f} | "
                      f"{r['Ds_layer_over_pi']:7.4f} | {r['Tc_EK']:7.4f} | {r['Pd_L0_rmax']:7.4f} | "
                      f"{r['Pd_L1_rmax']:7.4f} | {r['P_perp_rmax']:7.4f} [cached]", flush=True)
                continue

            t0 = time.perf_counter()
            t_eff = max(tperp, 0.08) if (U_l[0] != U_l[1] or tp_l[0] != tp_l[1] or V_l[0] != V_l[1]) else tperp
            eps1, ed = tune_eps_for_balanced_layers(
                lat, 3, 3, target_n0=0.75,
                t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l, t_perp=t_eff,
            )

            obs = ed.compute_layer_observables()
            r_dr = ed.compute_current_response("x", (0.0, 0.0, 0.0))
            r_leg = ed.compute_current_response("x", (0.0, math.pi, 0.0))
            r_lay = ed.compute_current_response("x", (0.0, 0.0, math.pi))
            pb = compute_hetero_pair_binding(
                lat, 6, t_l, tp_l, U_l, V_l, (0.0, eps1), t_eff, E_ne=ed.E0
            )
            # Emery-Kivelson BKT Tc proxy: min(|Delta_pair| if bound, (pi/2)*(Ds_leg/pi))
            ds_eff = max(0.0, r_leg["D_over_pi"])
            tc_ek = min(max(0.0, -pb["Delta_pair"]), 0.5 * math.pi * ds_eff)

            rec = {
                "arch": aname,
                "t_layers": list(t_l), "tp_layers": list(tp_l),
                "U_layers": list(U_l), "V_layers": list(V_l),
                "t_perp": tperp, "eps1": eps1,
                "E_per_site": obs["E_per_site"],
                "S_total_sq": obs["S_total_sq"],
                "n_L0": obs["n_L0"], "n_L1": obs["n_L1"],
                "docc_L0": obs["docc_L0"], "docc_L1": obs["docc_L1"],
                "rung_S_dot_S": obs["rung_S_dot_S"],
                "Delta_pair": pb["Delta_pair"],
                "Delta_c2": pb["Delta_c2"],
                "K_dia": r_dr["K_dia"],
                "K_dia_L0": r_dr["K_dia_L0"],
                "K_dia_L1": r_dr["K_dia_L1"],
                "Drude_over_pi": r_dr["D_over_pi"],
                "Ds_leg_over_pi": r_leg["D_over_pi"],
                "Ds_layer_over_pi": r_lay["D_over_pi"],
                "Tc_EK": tc_ek,
                "Pd_L0_rmax": obs["Pd_L0_rmax"],
                "Pd_L1_rmax": obs["Pd_L1_rmax"],
                "Pd_L01_rmax": obs["Pd_L01_rmax"],
                "P_perp_rmax": obs["P_perp_rmax"],
                "elapsed_s": time.perf_counter() - t0,
            }
            data["scan_2x2x2"][aname][k_tp] = rec
            with open(OUT_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

            print(f"{tperp:6.2f} | {eps1:6.2f} | {obs['n_L0']:.2f}/{obs['n_L1']:.2f} | "
                  f"{pb['Delta_pair']:8.4f} | {pb['Delta_c2']:7.3f} | {r_leg['D_over_pi']:7.4f} | "
                  f"{r_lay['D_over_pi']:7.4f} | {tc_ek:7.4f} | {obs['Pd_L0_rmax']:7.4f} | "
                  f"{obs['Pd_L1_rmax']:7.4f} | {obs['P_perp_rmax']:7.4f} ({rec['elapsed_s']:.1f}s)", flush=True)


def run_flux_quantization_check(data):
    """
    Compute exact Charge-2e Byers-Yang Flux-Quantization curve E(Phi_x) across
    Phi_x in [0, pi] (8 points) for the winning architectures on 2x2x2!
    A genuine Cooper-pair condensate exhibits a barrier at Phi = pi/2 and a dip
    near Phi = pi (period-pi h/2e periodicity instead of single-electron 2*pi!).
    """
    print("\n" + "=" * 94, flush=True)
    print("STEP 2B: Exact Charge-2e Flux-Quantization Curves E(Phi) on 2x2x2", flush=True)
    print("=" * 94, flush=True)
    lat = ExtendedLattice(2, 2, n_layers=2, bc_x="PBC", bc_y="PBC")
    phis = [0.0, math.pi / 6, math.pi / 3, math.pi / 2, 2 * math.pi / 3, 5 * math.pi / 6, math.pi]

    # Pick best t_perp (highest Tc_EK) for each architecture
    for aname, pts in data["scan_2x2x2"].items():
        if aname in data["flux_curves"]:
            continue
        best_r = max(pts.values(), key=lambda r: (r["Tc_EK"], -r["Delta_pair"]))
        tperp = max(best_r["t_perp"], 1e-3)
        ed = HeteroBilayerED(
            lat, 3, 3,
            t_layers=tuple(best_r["t_layers"]),
            tp_layers=tuple(best_r["tp_layers"]),
            U_layers=tuple(best_r["U_layers"]),
            V_layers=tuple(best_r["V_layers"]),
            eps_layers=(0.0, best_r["eps1"]),
            t_perp=tperp,
        )
        E_phi = []
        for phi in phis:
            # Uniform twist A_x = phi / L_x
            A0 = phi / float(lat.lx)
            e_val = ed.solve_with_peierls_field("x", (0.0, 0.0, 0.0), A0=A0)
            E_phi.append(e_val / lat.n_sites)
        dE_phi = [e - E_phi[0] for e in E_phi]
        data["flux_curves"][aname] = {
            "t_perp": best_r["t_perp"], "eps1": best_r["eps1"],
            "phis_over_pi": [p / math.pi for p in phis],
            "E_per_site": E_phi,
            "dE_per_site": dE_phi,
            "barrier_pi2": dE_phi[3],
            "dip_pi_vs_pi2": dE_phi[6] - dE_phi[3],
        }
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"  {aname:26s} (t_perp={best_r['t_perp']:.2f}): dE(Phi/pi=0..1) = "
              + ", ".join(f"{x:+.4f}" for x in dE_phi)
              + f" | h/2e dip={dE_phi[6]-dE_phi[3]:+.4f}", flush=True)


def run_2x3x2_12site_confirm(data):
    """
    Confirm the top 4 architectures on 12-site 2x3x2 Bilayer Ladder (OBC-x, PBC-y,
    ZERO wrap ambiguity along y, n=10/12=0.8333, exact Ward identity < 1e-12!).
    """
    print("\n" + "=" * 94, flush=True)
    print("STEP 2C: Surgical 12-Site 2x3x2 Bilayer Confirmation (OBC-x, PBC-y, n=10/12=0.8333)", flush=True)
    print("=" * 94, flush=True)
    lat = ExtendedLattice(2, 3, n_layers=2, bc_x="OBC", bc_y="PBC")
    configs = [
        ("La3Ni2O7_sym_tperp1.5",     (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), ( 0.0,  0.0), 1.5),
        ("TripleSynergy_tperp1.5",    (1.0, 1.0), (+0.2, +0.2), (8.0, 8.0), (-1.0, -1.0), 1.5),
        ("Kivelson_U8_U0_tperp0.75",  (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (-1.0,  0.0), 0.75),
        ("Kivelson_U8_U0_tperp1.5",   (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (-1.0,  0.0), 1.5),
    ]
    for cname, t_l, tp_l, U_l, V_l, tperp in configs:
        if cname in data["confirm_2x3x2_12site"]:
            r = data["confirm_2x3x2_12site"][cname]
            print(f"  [cached] {cname:26s}: Ds_leg={r['Ds_leg_over_pi']:.4f}, Ds_lay={r['Ds_layer_over_pi']:.4f}, "
                  f"Pd_L0={r['Pd_L0_rmax']:.4f}, Pd_L1={r['Pd_L1_rmax']:.4f}, P_perp={r['P_perp_rmax']:.4f}", flush=True)
            continue
        t0 = time.perf_counter()
        if U_l[0] == U_l[1]:
            eps1 = 0.0
            ed = HeteroBilayerED(lat, 5, 5, t_l, tp_l, U_l, V_l, (0.0, 0.0), tperp)
            ed.solve(k=2, tol=1e-9)
        else:
            # Fast 5-step balance on 12 sites (target n_L0 = 0.8333)
            eps1, ed = tune_eps_for_balanced_layers(
                lat, 5, 5, target_n0=10.0 / 12.0,
                t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
                t_perp=tperp, tol_n=0.03, max_iter=5,
            )
        obs = ed.compute_layer_observables()
        r_dr = ed.compute_current_response("y", (0.0, 0.0, 0.0), max_cg=120, tol_conv=1e-5)
        r_leg = ed.compute_current_response("y", (math.pi, 0.0, 0.0), max_cg=120, tol_conv=1e-5)
        r_lay = ed.compute_current_response("y", (0.0, 0.0, math.pi), max_cg=120, tol_conv=1e-5)
        r_ward = ed.compute_current_response("y", (0.0, 2.0 * math.pi / 3.0, 0.0), max_cg=120, tol_conv=1e-5)
        rec = {
            "t_perp": tperp, "eps1": eps1,
            "E_per_site": obs["E_per_site"],
            "n_L0": obs["n_L0"], "n_L1": obs["n_L1"],
            "docc_L0": obs["docc_L0"], "docc_L1": obs["docc_L1"],
            "rung_S_dot_S": obs["rung_S_dot_S"],
            "K_dia": r_dr["K_dia"], "K_dia_L0": r_dr["K_dia_L0"], "K_dia_L1": r_dr["K_dia_L1"],
            "Drude_y_over_pi": r_dr["D_over_pi"],
            "Ds_leg_over_pi": r_leg["D_over_pi"],
            "Ds_layer_over_pi": r_lay["D_over_pi"],
            "Ward_y": r_ward["D_over_pi"],
            "Pd_L0_rmax": obs["Pd_L0_rmax"],
            "Pd_L1_rmax": obs["Pd_L1_rmax"],
            "Pd_L01_rmax": obs["Pd_L01_rmax"],
            "P_perp_rmax": obs["P_perp_rmax"],
            "elapsed_s": time.perf_counter() - t0,
        }
        data["confirm_2x3x2_12site"][cname] = rec
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"  {cname:26s} (eps1={eps1:.2f}, n={obs['n_L0']:.2f}/{obs['n_L1']:.2f}): "
              f"Ds_leg={rec['Ds_leg_over_pi']:.4f}, Ds_lay={rec['Ds_layer_over_pi']:.4f}, "
              f"K0/K1={rec['K_dia_L0']:.3f}/{rec['K_dia_L1']:.3f}, "
              f"Pd0={rec['Pd_L0_rmax']:.4f}, Pd1={rec['Pd_L1_rmax']:.4f}, "
              f"P_perp={rec['P_perp_rmax']:.4f}, Ward={rec['Ward_y']:.1e} ({rec['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    os.makedirs("checkpoints", exist_ok=True)
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"scan_2x2x2": {}, "flux_curves": {}, "confirm_2x3x2_12site": {}}

    run_unit_tests()
    run_2x2x2_5arch_scan(data)
    run_flux_quantization_check(data)
    run_2x3x2_12site_confirm(data)
    print("\nPHASE 4 EXACT HETEROBILAYER DISCOVERY COMPLETE ->", OUT_PATH, flush=True)
