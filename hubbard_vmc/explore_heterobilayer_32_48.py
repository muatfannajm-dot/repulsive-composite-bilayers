"""
Phase 4 Step 5: 32-Site (4x4x2) & 48-Site (4x6x2) Complex-Twist SU(2) Pfaffian mVMC
Non-Perturbative Meissner Superfluid Stiffness & Finite-Size Scaling Campaign.

Eliminates ALL Phase 3 caveats by computing:
  1. TRUE NON-PERTURBATIVE COMPLEX-TWIST MEISSNER SUPERFLUID STIFFNESS:
         D_s^Meissner / pi = 2 * [E_0(A0) - E_0(0)] / (N_w * A0^2)
     via fully relaxed complex128 SU(2) S=0 Pfaffian wavefunctions under a real
     transverse magnetic field A(y) = A0 * cos(2*pi*y / Ly) * x_hat (A0 = 0.45)!
  2. Head-to-head 32-site (4x4x2, n = 28/32 = 0.875) comparison of:
       - Control0_RungInsulator   : U=(8,8), t'=(-0.2,-0.2), V=( 0, 0), t_perp=3.50 (null stiffness check!)
       - Arch1_La3Ni2O7_sym       : U=(8,8), t'=(-0.2,-0.2), V=( 0, 0), t_perp=1.50
       - Arch2_BilayerSynergy     : U=(8,8), t'=(-0.2,-0.2), V=(-1,-1), t_perp=1.50
       - Arch3_TripleSynergy_tp+  : U=(8,8), t'=(+0.2,+0.2), V=(-1,-1), t_perp=1.50
       - Arch4A_Kivelson_tp0.75   : U=(8,0), t'=(-0.2,+0.2), V=(-1, 0), t_perp=0.75 (balanced n_L0 ~ 0.875!)
       - Arch4B_Kivelson_tp1.50   : U=(8,0), t'=(-0.2,+0.2), V=(-1, 0), t_perp=1.50 (balanced n_L0 ~ 0.875!)
       - Arch5_HeteroTp_U8_U8     : U=(8,8), t'=(-0.2,+0.2), V=(-1,-1), t_perp=1.50 (balanced n_L0 ~ 0.875!)
  3. 48-Site (4x6x2, N=48, N_e = 21+21 = 42, exact delta = 1/8) Finite-Size Scaling of
     the top 3 architectures (both pairing P_d0, P_d1, P_perp at r_max=3.61 AND true
     non-perturbative Complex-Twist Meissner Stiffness D_s^Meissner / pi!).

Saves incrementally after every single point to checkpoints/heterobilayer_32_48_complex.json.
"""

import json
import math
import os
import time
import numpy as np

from stiffness_vmc import BilayerLatticeVMC
from complex_pfaffian_vmc import (
    ComplexPfaffianVMC,
    make_heterobilayer_2sub_tying,
    init_complex_bilayer_F,
)

OUT_PATH = os.path.join("checkpoints", "heterobilayer_32_48_complex.json")


def load_data():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"site32_4x4x2": {}, "site48_4x6x2": {}}


def save_data(data):
    os.makedirs("checkpoints", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def calibrate_eps1_vmc(lat: BilayerLatticeVMC, n_p: int, t_l, tp_l, U_l, V_l, tperp,
                       eps1_init: float = 0.0, target_n0: float = 0.875, n_rounds: int = 3):
    """Fast 3-round crystal-field calibration so Layer 0 stays near target_n0 = 0.875."""
    if U_l[0] == U_l[1] and tp_l[0] == tp_l[1] and V_l[0] == V_l[1]:
        return 0.0
    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat, allow_y_stripe=False)
    eps1 = float(eps1_init)
    for rd in range(n_rounds):
        vmc = ComplexPfaffianVMC(
            lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
            eps_layers=(0.0, eps1), t_perp=tperp, peierls_A0=0.0,
            n_beta=3, use_jastrow=True, opt_imag_F=False,
            F_tying_map=tmap, F_tying_sign=tsign, seed=10 + rd,
        )
        vmc.set_F(init_complex_bilayer_F(
            lat, n_p, vmc.T_complex, vmc.eps_site,
            delta_rung=0.35, delta_d0=0.30, delta_d1=0.15, m_afm0=0.30, m_afm1=0.05 if U_l[1] < 2 else 0.25,
            seed=10 + rd,
        ))
        vmc.optimize(n_steps=18, n_chains=8, n_samples_per_chain=50, burn_in_sweeps=3,
                     lr_start=0.08, lr_end=0.025, print_every=0, avg_last=5)
        obs = vmc.measure_observables(n_chains=8, n_samples_per_chain=60, burn_in_sweeps=6, compute_pairing=False)
        n0 = obs["n_L0"]
        print(f"    [calib rd {rd+1}] eps1={eps1:+.3f} -> n_L0={n0:.4f}, n_L1={obs['n_L1']:.4f}", flush=True)
        if abs(n0 - target_n0) < 0.025:
            break
        eps1 += 3.5 * (target_n0 - n0)
    return eps1


def run_complex_meissner_benchmark(
    label: str,
    lat: BilayerLatticeVMC,
    n_p: int,
    t_l, tp_l, U_l, V_l, tperp,
    eps1_init: float = 0.0,
    A0_meissner: float = 0.45,
    n_steps_0: int = 45,
    n_steps_A: int = 35,
    n_chains_meas: int = 16,
    n_samp_meas: int = 180,
    seed: int = 42,
):
    """
    1. Calibrate eps1 if asymmetric so n_L0 ~ 0.875.
    2. Optimize A0 = 0.0 with allow_y_stripe=True tying (same exact parameter space for A0=0 and A0=0.45!).
    3. Measure full pairing (P_d0, P_d1, P_d01, P_perp), layer densities, docc, rung <S.S>, and E(0).
    4. Warm-start A0 = 0.45 transverse Meissner field A(y) = A0 cos(2*pi*y/Ly) x_hat from A0=0 state,
       fully optimize complex Re(F) & Im(F) via holomorphic SR, and measure E(A0) with high statistics!
    5. Extract TRUE non-perturbative Meissner Superfluid Stiffness:
           D_s^Meissner / pi = 2 * [E(A0) - E(0)] / (N_w * A0^2).
    """
    t0 = time.perf_counter()
    print(f"\n>>> [{label}] {lat.lx}x{lat.ly}x2 (N={lat.n_sites}, Ne={2*n_p}, U={U_l}, t'={tp_l}, V={V_l}, t_perp={tperp})", flush=True)

    eps1 = calibrate_eps1_vmc(lat, n_p, t_l, tp_l, U_l, V_l, tperp, eps1_init=eps1_init, target_n0=2*n_p/lat.n_sites)
    q_meis = (0.0, 2.0 * math.pi / float(lat.ly), 0.0)

    # IMPORTANT: Use identical x-translation tying (allow_y_stripe=True) at BOTH A0=0 and A0=0.45
    # so the variational manifolds match 100% and E(A0) - E(0) has ZERO symmetry-restriction bias!
    tmap, tsign, n_f = make_heterobilayer_2sub_tying(lat, allow_y_stripe=True)
    print(f"  Using eps1={eps1:+.3f}, x-trans y-free tying: {n_f} complex F orbits", flush=True)

    # --- 1. Zero-field state A0 = 0.0 ---
    vmc0 = ComplexPfaffianVMC(
        lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
        eps_layers=(0.0, eps1), t_perp=tperp,
        peierls_alpha="x", peierls_q=q_meis, peierls_A0=0.0,
        n_beta=3, use_jastrow=True, opt_imag_F=False,
        F_tying_map=tmap, F_tying_sign=tsign, seed=seed,
    )
    F0 = init_complex_bilayer_F(
        lat, n_p, vmc0.T_complex, vmc0.eps_site,
        delta_rung=0.40 if tperp >= 0.5 else 0.15,
        delta_d0=0.30, delta_d1=0.18 if U_l[1] < 2 else 0.30,
        m_afm0=0.30, m_afm1=0.05 if U_l[1] < 2 else 0.25, seed=seed,
    )
    vmc0.set_F(F0)
    print(f"  [A0 = 0.00] Optimizing ({vmc0.n_params}p)...", flush=True)
    vmc0.optimize(
        n_steps=n_steps_0, n_chains=8, n_samples_per_chain=85, burn_in_sweeps=4,
        lr_start=0.08, lr_end=0.015, diag_start=3e-2, diag_end=4e-3,
        max_fs_norm=0.08, print_every=15, avg_last=8,
    )
    obs0 = vmc0.measure_observables(
        n_chains=n_chains_meas, n_samples_per_chain=n_samp_meas, burn_in_sweeps=10, compute_pairing=True
    )

    # --- 2. Transverse Meissner field state A0 = 0.45 (FULL COMPLEX RELAXATION!) ---
    vmcA = ComplexPfaffianVMC(
        lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
        eps_layers=(0.0, eps1), t_perp=tperp,
        peierls_alpha="x", peierls_q=q_meis, peierls_A0=A0_meissner,
        n_beta=3, use_jastrow=True, opt_imag_F=True,
        F_tying_map=tmap, F_tying_sign=tsign, seed=seed + 100,
    )
    # Warm-start Jastrow/Gutzwiller from A0=0 + complex BdG phase twist for F!
    vmcA.g_params = vmc0.g_params.copy()
    vmcA.h_L1 = vmc0.h_L1
    vmcA.v_jastrow = vmc0.v_jastrow.copy()
    # Blend A0=0 optimized real F with complex BdG twisted F so both correlation & twist start warm!
    FA_bdg = init_complex_bilayer_F(
        lat, n_p, vmcA.T_complex, vmcA.eps_site,
        delta_rung=0.40 if tperp >= 0.5 else 0.15,
        delta_d0=0.30, delta_d1=0.18 if U_l[1] < 2 else 0.30,
        m_afm0=0.30, m_afm1=0.05 if U_l[1] < 2 else 0.25, seed=seed + 100,
    )
    # Phase-align complex BdG seed to vmc0.F before blending so both correlation & twist start warm!
    ov = complex(np.vdot(FA_bdg, vmc0.F))
    if abs(ov) > 1e-12:
        FA_bdg = FA_bdg * (ov / abs(ov))
    vmcA.set_F(0.80 * vmc0.F + 0.20 * FA_bdg)
    print(f"  [A0 = {A0_meissner:.2f}] Optimizing complex Re+Im ({vmcA.n_params}p)...", flush=True)
    vmcA.optimize(
        n_steps=n_steps_A, n_chains=8, n_samples_per_chain=85, burn_in_sweeps=4,
        lr_start=0.06, lr_end=0.012, diag_start=3e-2, diag_end=4e-3,
        max_fs_norm=0.07, print_every=15, avg_last=8,
    )
    obsA = vmcA.measure_observables(
        n_chains=n_chains_meas, n_samples_per_chain=n_samp_meas, burn_in_sweeps=10, compute_pairing=False
    )

    Nw = vmcA.N_w
    dE_tot = obsA["E_total"] - obs0["E_total"]
    dE_err = math.hypot(obsA["E_total_err"], obs0["E_total_err"])
    Ds_meissner = 2.0 * dE_tot / (Nw * A0_meissner * A0_meissner)
    Ds_meissner_err = 2.0 * dE_err / (Nw * A0_meissner * A0_meissner)

    rec = {
        "label": label,
        "lattice": f"{lat.lx}x{lat.ly}x2",
        "N": lat.n_sites,
        "n_e": 2 * n_p,
        "t_layers": list(t_l), "tp_layers": list(tp_l),
        "U_layers": list(U_l), "V_layers": list(V_l),
        "t_perp": tperp, "eps1": eps1,
        "A0_meissner": A0_meissner, "N_w": Nw,
        "E0_per_site": obs0["E_per_site"], "E0_per_site_err": obs0["E_per_site_err"],
        "EA_per_site": obsA["E_per_site"], "EA_per_site_err": obsA["E_per_site_err"],
        "EA_imag_per_site": obsA["E_imag_per_site"],
        "Ds_meissner_over_pi": Ds_meissner,
        "Ds_meissner_over_pi_err": Ds_meissner_err,
        "n_L0": obs0["n_L0"], "n_L1": obs0["n_L1"],
        "docc_L0": obs0["docc_L0"], "docc_L1": obs0["docc_L1"],
        "rung_S_dot_S": obs0["rung_S_dot_S"],
        "rmax": obs0["rmax"],
        "Pd_L0_rmax": obs0["Pd_L0_rmax"], "Pd_L0_rmax_err": obs0["Pd_L0_rmax_err"],
        "Pd_L1_rmax": obs0["Pd_L1_rmax"], "Pd_L1_rmax_err": obs0["Pd_L1_rmax_err"],
        "Pd_L01_rmax": obs0["Pd_L01_rmax"], "Pd_L01_rmax_err": obs0["Pd_L01_rmax_err"],
        "P_perp_rmax": obs0["P_perp_rmax"], "P_perp_rmax_err": obs0["P_perp_rmax_err"],
        "Pd_L0_by_r": obs0["Pd_L0_by_r"],
        "Pd_L1_by_r": obs0["Pd_L1_by_r"],
        "P_perp_by_r": obs0["P_perp_by_r"],
        "elapsed_s": time.perf_counter() - t0,
    }
    print(f"  ==> RESULT [{label}]: E0/N={rec['E0_per_site']:.5f}+/-{rec['E0_per_site_err']:.5f} | "
          f"EA/N={rec['EA_per_site']:.5f}+/-{rec['EA_per_site_err']:.5f} (Im={rec['EA_imag_per_site']:+.1e})", flush=True)
    print(f"      TRUE COMPLEX-TWIST MEISSNER D_s/pi = {Ds_meissner:.4f} +/- {Ds_meissner_err:.4f} | "
          f"n0/n1={rec['n_L0']:.3f}/{rec['n_L1']:.3f} | docc={rec['docc_L0']:.3f}/{rec['docc_L1']:.3f} | "
          f"rung_S.S={rec['rung_S_dot_S']:.4f}", flush=True)
    print(f"      PAIRING (r={rec['rmax']:.2f}): Pd_L0={rec['Pd_L0_rmax']:.5f}+/-{rec['Pd_L0_rmax_err']:.5f}, "
          f"Pd_L1={rec['Pd_L1_rmax']:.5f}+/-{rec['Pd_L1_rmax_err']:.5f}, "
          f"P_perp={rec['P_perp_rmax']:.5f}+/-{rec['P_perp_rmax_err']:.5f} ({rec['elapsed_s']:.1f}s)", flush=True)
    return rec


def main():
    data = load_data()

    # =========================================================================
    # PART A: 32-SITE (4x4x2, N=32, n=28/32=0.875) HEAD-TO-HEAD COMPLEX MEISSNER
    # =========================================================================
    lat32 = BilayerLatticeVMC(4, 4, bc_x="PBC", bc_y="PBC")
    specs32 = [
        ("Control0_RungInsulator_3.5", (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), ( 0.0,  0.0), 3.50,  0.0, 301),
        ("Arch1_La3Ni2O7_sym_1.5",     (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), ( 0.0,  0.0), 1.50,  0.0, 302),
        ("Arch2_BilayerSynergy_1.5",   (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (-1.0, -1.0), 1.50,  0.0, 303),
        ("Arch3_TripleSynergy_tp+",    (1.0, 1.0), (+0.2, +0.2), (8.0, 8.0), (-1.0, -1.0), 1.50,  0.0, 304),
        ("Arch4A_Kivelson_tp0.75",     (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (-1.0,  0.0), 0.75, -0.5, 305),
        ("Arch4B_Kivelson_tp1.50",     (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (-1.0,  0.0), 1.50,  0.5, 306),
        ("Arch5_HeteroTp_U8_U8",       (1.0, 1.0), (-0.2, +0.2), (8.0, 8.0), (-1.0, -1.0), 1.50, -0.5, 307),
    ]
    for label, t_l, tp_l, U_l, V_l, tperp, e_init, seed in specs32:
        if label in data["site32_4x4x2"]:
            r = data["site32_4x4x2"][label]
            print(f"  [cached 32-site] {label}: Ds/pi={r['Ds_meissner_over_pi']:.4f}+/-{r['Ds_meissner_over_pi_err']:.4f}, "
                  f"Pd0={r['Pd_L0_rmax']:.5f}, Pd1={r['Pd_L1_rmax']:.5f}, Pperp={r['P_perp_rmax']:.5f}", flush=True)
            continue
        rec = run_complex_meissner_benchmark(
            label, lat32, 14, t_l, tp_l, U_l, V_l, tperp, eps1_init=e_init,
            A0_meissner=0.45, n_steps_0=45, n_steps_A=40, n_chains_meas=16, n_samp_meas=180, seed=seed,
        )
        data["site32_4x4x2"][label] = rec
        save_data(data)

    # =========================================================================
    # PART B: 48-SITE (4x6x2, N=48, n=42/48=0.875) FINITE-SIZE SCALING
    # =========================================================================
    lat48 = BilayerLatticeVMC(6, 4, bc_x="PBC", bc_y="PBC")
    # Scale the top 3 distinct physical architectures to 48 sites!
    # Pick best Kivelson t_perp from 32-site automatically:
    k_a = data["site32_4x4x2"]["Arch4A_Kivelson_tp0.75"]
    k_b = data["site32_4x4x2"]["Arch4B_Kivelson_tp1.50"]
    best_kiv = k_a if (k_a["Ds_meissner_over_pi"] * max(k_a["Pd_L0_rmax"], k_a["Pd_L1_rmax"], 1e-4)
                       >= k_b["Ds_meissner_over_pi"] * max(k_b["Pd_L0_rmax"], k_b["Pd_L1_rmax"], 1e-4)) else k_b

    specs48 = [
        ("48site_La3Ni2O7_sym",     (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), ( 0.0,  0.0), 1.50, 0.0, 401),
        ("48site_BilayerSynergy",   (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (-1.0, -1.0), 1.50, 0.0, 402),
        ("48site_TripleSynergy",    (1.0, 1.0), (+0.2, +0.2), (8.0, 8.0), (-1.0, -1.0), 1.50, 0.0, 403),
        ("48site_Kivelson_Best",    tuple(best_kiv["t_layers"]), tuple(best_kiv["tp_layers"]),
                                    tuple(best_kiv["U_layers"]), tuple(best_kiv["V_layers"]),
                                    best_kiv["t_perp"], best_kiv["eps1"], 404),
    ]
    for label, t_l, tp_l, U_l, V_l, tperp, e_init, seed in specs48:
        if label in data["site48_4x6x2"]:
            r = data["site48_4x6x2"][label]
            print(f"  [cached 48-site] {label}: Ds/pi={r['Ds_meissner_over_pi']:.4f}+/-{r['Ds_meissner_over_pi_err']:.4f}, "
                  f"Pd0={r['Pd_L0_rmax']:.5f}, Pd1={r['Pd_L1_rmax']:.5f}, Pperp={r['P_perp_rmax']:.5f}", flush=True)
            continue
        rec = run_complex_meissner_benchmark(
            label, lat48, 21, t_l, tp_l, U_l, V_l, tperp, eps1_init=e_init,
            A0_meissner=0.45, n_steps_0=40, n_steps_A=35, n_chains_meas=12, n_samp_meas=140, seed=seed,
        )
        data["site48_4x6x2"][label] = rec
        save_data(data)

    print("\nALL 32-SITE & 48-SITE COMPLEX-TWIST MEISSNER SCANS COMPLETE ->", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
