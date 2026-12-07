"""
Phase 4 Step 5B: Precision Layer-Resolved Hellmann-Feynman Meissner Superfluid Stiffness
& 32-Site (4x4x2) -> 48-Site (6x4x2, delta = 1/8) Finite-Size Scaling Campaign.

Uses the exact variational Hellmann-Feynman theorem:
    dE(A0) / dA0 = <Psi(A0)| dH(A0)/dA0 |Psi(A0)> = N_w * A0 * (D_s^HF / pi)
    D_s^HF / pi  = K_dia - Lambda_para  =  0.5 * (D_s^{L0} / pi + D_s^{L1} / pi)

Eliminates O(0.08) energy-subtraction noise -> O(0.008) precision, directly separates
diamagnetic (K_dia) vs non-perturbative paramagnetic backflow (Lambda_para) per layer,
and includes:
  - Null Insulator Control (Control0, t_perp=3.5) on BOTH 32 and 48 sites
  - 8 architectures on 32 sites (4x4x2, n=28/32=0.875) incl. Pure Repulsive Kivelson (V=0)
  - 5 architectures on 48 sites (6x4x2, n=42/48=0.875, r_max=3.61)
  - Linear-response A0-invariance check (A0=0.20 vs A0=0.35) on Control0, La3Ni2O7,
    TripleSynergy, and Kivelson!

Saves incrementally to checkpoints/meissner_hf_32_48.json.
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

OUT_PATH = os.path.join("checkpoints", "meissner_hf_32_48.json")


def load_data():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"site32_4x4x2": {}, "site48_6x4x2": {}, "linearity_checks_32": {}}


def save_data(data):
    os.makedirs("checkpoints", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def calibrate_eps1(lat: BilayerLatticeVMC, n_p: int, t_l, tp_l, U_l, V_l, tperp,
                   eps1_init: float = 0.0, target_n0: float = 0.875, n_rounds: int = 3):
    if U_l[0] == U_l[1] and tp_l[0] == tp_l[1] and V_l[0] == V_l[1]:
        return 0.0
    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat, allow_y_stripe=False)
    eps1 = float(eps1_init)
    for rd in range(n_rounds):
        vmc = ComplexPfaffianVMC(
            lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
            eps_layers=(0.0, eps1), t_perp=tperp, peierls_A0=0.0,
            n_beta=3, use_jastrow=True, opt_imag_F=False,
            F_tying_map=tmap, F_tying_sign=tsign, seed=20 + rd,
        )
        vmc.set_F(init_complex_bilayer_F(
            lat, n_p, vmc.T_complex, vmc.eps_site,
            delta_rung=0.35, delta_d0=0.30, delta_d1=0.15,
            m_afm0=0.30, m_afm1=0.05 if U_l[1] < 2 else 0.25, seed=20 + rd,
        ))
        vmc.optimize(n_steps=20, n_chains=8, n_samples_per_chain=60, burn_in_sweeps=3,
                     lr_start=0.07, lr_end=0.015, diag_start=5e-2, diag_end=1.5e-2,
                     max_fs_norm=0.06, print_every=0, avg_last=4)
        obs = vmc.measure_observables(n_chains=8, n_samples_per_chain=70, burn_in_sweeps=6, compute_pairing=False)
        n0 = obs["n_L0"]
        print(f"    [calib rd {rd+1}] eps1={eps1:+.3f} -> n_L0={n0:.4f}, n_L1={obs['n_L1']:.4f}", flush=True)
        if abs(n0 - target_n0) < 0.020:
            break
        eps1 += 4.0 * (target_n0 - n0)
    return eps1


def run_hf_point(
    label: str,
    lat: BilayerLatticeVMC,
    n_p: int,
    t_l, tp_l, U_l, V_l, tperp,
    eps1_init: float = 0.0,
    skip_calib: bool = False,
    A0_meissner: float = 0.35,
    n_steps_0: int = 45,
    n_steps_A: int = 55,
    n_samp_sr: int = 95,
    diag_end: float = 1.5e-2,
    n_chains_meas: int = 16,
    n_samp_meas: int = 200,
    measure_zero_field: bool = True,
    seed: int = 42,
):
    t0 = time.perf_counter()
    print(f"\n>>> [{label}] {lat.lx}x{lat.ly}x2 (N={lat.n_sites}, Ne={2*n_p}, U={U_l}, t'={tp_l}, V={V_l}, t_perp={tperp}, A0={A0_meissner})", flush=True)

    eps1 = eps1_init if skip_calib else calibrate_eps1(
        lat, n_p, t_l, tp_l, U_l, V_l, tperp, eps1_init=eps1_init, target_n0=2 * n_p / lat.n_sites
    )
    q_meis = (0.0, 2.0 * math.pi / float(lat.ly), 0.0)
    tmap, tsign, n_f = make_heterobilayer_2sub_tying(lat, allow_y_stripe=True)

    obs0 = None
    vmc0 = None
    if measure_zero_field:
        vmc0 = ComplexPfaffianVMC(
            lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
            eps_layers=(0.0, eps1), t_perp=tperp,
            peierls_alpha="x", peierls_q=q_meis, peierls_A0=0.0,
            n_beta=3, use_jastrow=True, opt_imag_F=False,
            F_tying_map=tmap, F_tying_sign=tsign, seed=seed,
        )
        vmc0.set_F(init_complex_bilayer_F(
            lat, n_p, vmc0.T_complex, vmc0.eps_site,
            delta_rung=0.55 if tperp >= 2.5 else (0.35 if tperp >= 0.5 else 0.15),
            delta_d0=0.30, delta_d1=0.18 if U_l[1] < 2 else 0.30,
            m_afm0=0.30, m_afm1=0.05 if U_l[1] < 2 else 0.25, seed=seed,
        ))
        print(f"  [A0 = 0.00] Optimizing ({vmc0.n_params}p, eps1={eps1:+.3f})...", flush=True)
        vmc0.optimize(
            n_steps=n_steps_0, n_chains=8, n_samples_per_chain=n_samp_sr, burn_in_sweeps=4,
            lr_start=0.06, lr_end=0.008, diag_start=5e-2, diag_end=diag_end,
            max_fs_norm=0.05, print_every=20, avg_last=4,
        )
        obs0 = vmc0.measure_observables(
            n_chains=n_chains_meas, n_samples_per_chain=n_samp_meas, burn_in_sweeps=10, compute_pairing=True
        )

    # Full complex relaxation under transverse Meissner field A(y) = A0 cos(2*pi*y/Ly) x_hat
    vmcA = ComplexPfaffianVMC(
        lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
        eps_layers=(0.0, eps1), t_perp=tperp,
        peierls_alpha="x", peierls_q=q_meis, peierls_A0=A0_meissner,
        n_beta=3, use_jastrow=True, opt_imag_F=True,
        F_tying_map=tmap, F_tying_sign=tsign, seed=seed + 100,
    )
    FA_bdg = init_complex_bilayer_F(
        lat, n_p, vmcA.T_complex, vmcA.eps_site,
        delta_rung=0.55 if tperp >= 2.5 else (0.35 if tperp >= 0.5 else 0.15),
        delta_d0=0.30, delta_d1=0.18 if U_l[1] < 2 else 0.30,
        m_afm0=0.30, m_afm1=0.05 if U_l[1] < 2 else 0.25, seed=seed + 100,
    )
    if vmc0 is not None:
        vmcA.g_params = vmc0.g_params.copy()
        vmcA.h_L1 = vmc0.h_L1
        vmcA.v_jastrow = vmc0.v_jastrow.copy()
        ov = complex(np.vdot(FA_bdg, vmc0.F))
        if abs(ov) > 1e-12:
            FA_bdg = FA_bdg * (ov / abs(ov))
        vmcA.set_F(0.75 * vmc0.F + 0.25 * FA_bdg)
    else:
        vmcA.set_F(FA_bdg)

    print(f"  [A0 = {A0_meissner:.2f}] Optimizing complex Re+Im ({vmcA.n_params}p)...", flush=True)
    histA = vmcA.optimize(
        n_steps=n_steps_A, n_chains=8, n_samples_per_chain=n_samp_sr, burn_in_sweeps=4,
        lr_start=0.06, lr_end=0.008, diag_start=5e-2, diag_end=diag_end,
        max_fs_norm=0.05, print_every=20, avg_last=4,
    )
    obsA = vmcA.measure_observables(
        n_chains=n_chains_meas, n_samples_per_chain=n_samp_meas, burn_in_sweeps=10, compute_pairing=False
    )

    rec = {
        "label": label,
        "lattice": f"{lat.lx}x{lat.ly}x2",
        "N": lat.n_sites,
        "n_e": 2 * n_p,
        "t_layers": list(t_l), "tp_layers": list(tp_l),
        "U_layers": list(U_l), "V_layers": list(V_l),
        "t_perp": tperp, "eps1": eps1,
        "A0_meissner": A0_meissner, "N_w": vmcA.N_w,
        "EA_per_site": obsA["E_per_site"], "EA_per_site_err": obsA["E_per_site_err"],
        "EA_var_per_site": obsA["E_var_per_site"],
        "EA_imag_per_site": obsA["E_imag_per_site"],
        "final_fs_norm": float(histA[-1]["fs_norm"]),
        "K_dia_HF": obsA["K_dia_HF"], "K_dia_HF_err": obsA["K_dia_HF_err"],
        "K_dia_L0": obsA["K_dia_L0"], "K_dia_L0_err": obsA["K_dia_L0_err"],
        "K_dia_L1": obsA["K_dia_L1"], "K_dia_L1_err": obsA["K_dia_L1_err"],
        "Lambda_para_HF": obsA["Lambda_para_HF"], "Lambda_para_HF_err": obsA["Lambda_para_HF_err"],
        "Lambda_para_L0": obsA["Lambda_para_L0"], "Lambda_para_L0_err": obsA["Lambda_para_L0_err"],
        "Lambda_para_L1": obsA["Lambda_para_L1"], "Lambda_para_L1_err": obsA["Lambda_para_L1_err"],
        "Ds_HF_over_pi": obsA["Ds_HF_over_pi"], "Ds_HF_over_pi_err": obsA["Ds_HF_over_pi_err"],
        "Ds_HF_L0_over_pi": obsA["Ds_HF_L0_over_pi"], "Ds_HF_L0_over_pi_err": obsA["Ds_HF_L0_over_pi_err"],
        "Ds_HF_L1_over_pi": obsA["Ds_HF_L1_over_pi"], "Ds_HF_L1_over_pi_err": obsA["Ds_HF_L1_over_pi_err"],
        "n_L0": obsA["n_L0"], "n_L1": obsA["n_L1"],
        "docc_L0": obsA["docc_L0"], "docc_L1": obsA["docc_L1"],
        "rung_S_dot_S": obsA["rung_S_dot_S"],
        "elapsed_s": time.perf_counter() - t0,
    }
    if obs0 is not None:
        rec.update({
            "E0_per_site": obs0["E_per_site"], "E0_per_site_err": obs0["E_per_site_err"],
            "E0_var_per_site": obs0["E_var_per_site"],
            "n_L0": obs0["n_L0"], "n_L1": obs0["n_L1"],
            "docc_L0": obs0["docc_L0"], "docc_L1": obs0["docc_L1"],
            "rung_S_dot_S": obs0["rung_S_dot_S"],
            "rmax": obs0["rmax"],
            "Pd_L0_rmax": obs0["Pd_L0_rmax"], "Pd_L0_rmax_err": obs0["Pd_L0_rmax_err"],
            "Pd_L1_rmax": obs0["Pd_L1_rmax"], "Pd_L1_rmax_err": obs0["Pd_L1_rmax_err"],
            "Pd_L01_rmax": obs0["Pd_L01_rmax"], "Pd_L01_rmax_err": obs0["Pd_L01_rmax_err"],
            "P_perp_rmax": obs0["P_perp_rmax"], "P_perp_rmax_err": obs0["P_perp_rmax_err"],
            "Pd_L0_by_r": obs0["Pd_L0_by_r"], "Pd_L1_by_r": obs0["Pd_L1_by_r"],
            "P_perp_by_r": obs0["P_perp_by_r"],
        })

    print(f"  ==> [{label}] HF MEISSNER (A0={A0_meissner}): K_dia={rec['K_dia_HF']:.4f} - Lam_para={rec['Lambda_para_HF']:.4f} "
          f"=> D_s^HF/pi = {rec['Ds_HF_over_pi']:.4f} +/- {rec['Ds_HF_over_pi_err']:.4f} "
          f"(L0={rec['Ds_HF_L0_over_pi']:.4f}+/-{rec['Ds_HF_L0_over_pi_err']:.4f} [K={rec['K_dia_L0']:.3f},P={rec['Lambda_para_L0']:.3f}], "
          f"L1={rec['Ds_HF_L1_over_pi']:.4f}+/-{rec['Ds_HF_L1_over_pi_err']:.4f} [K={rec['K_dia_L1']:.3f},P={rec['Lambda_para_L1']:.3f}])", flush=True)
    if obs0 is not None:
        print(f"      ZERO-FIELD: E0/N={rec['E0_per_site']:.5f}, n0/n1={rec['n_L0']:.3f}/{rec['n_L1']:.3f}, "
              f"docc={rec['docc_L0']:.3f}/{rec['docc_L1']:.3f}, S.S={rec['rung_S_dot_S']:.4f} | "
              f"Pd0={rec['Pd_L0_rmax']:.5f}+/-{rec['Pd_L0_rmax_err']:.5f}, "
              f"Pd1={rec['Pd_L1_rmax']:.5f}+/-{rec['Pd_L1_rmax_err']:.5f}, "
              f"Pperp={rec['P_perp_rmax']:.5f}+/-{rec['P_perp_rmax_err']:.5f} ({rec['elapsed_s']:.1f}s)", flush=True)
    return rec


def main():
    data = load_data()

    # =========================================================================
    # PART A: 32-SITE (4x4x2, N=32, n=28/32=0.875) LAYER-RESOLVED HF MEISSNER
    # =========================================================================
    lat32 = BilayerLatticeVMC(4, 4, bc_x="PBC", bc_y="PBC")
    specs32 = [
        ("Control0_RungInsulator_3.5", (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), ( 0.0,  0.0), 3.50,  0.00, 501),
        ("Arch1_La3Ni2O7_sym_1.5",     (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), ( 0.0,  0.0), 1.50,  0.00, 502),
        ("Arch2_BilayerSynergy_1.5",   (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (-1.0, -1.0), 1.50,  0.00, 503),
        ("Arch3_TripleSynergy_tp+",    (1.0, 1.0), (+0.2, +0.2), (8.0, 8.0), (-1.0, -1.0), 1.50,  0.00, 504),
        ("Arch4A_Kivelson_tp0.75",     (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (-1.0,  0.0), 0.75, -0.75, 505),
        ("Arch4B_Kivelson_tp1.50",     (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (-1.0,  0.0), 1.50, -0.45, 506),
        ("Arch4C_Kivelson_PureU8_U0",  (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), ( 0.0,  0.0), 0.75, +1.50, 507),
        ("Arch5_HeteroTp_U8_U8",       (1.0, 1.0), (-0.2, +0.2), (8.0, 8.0), (-1.0, -1.0), 1.50, -0.35, 508),
    ]
    for label, t_l, tp_l, U_l, V_l, tperp, e_init, seed in specs32:
        if label in data["site32_4x4x2"]:
            r = data["site32_4x4x2"][label]
            print(f"  [cached 32] {label}: Ds_HF={r['Ds_HF_over_pi']:.4f}+/-{r['Ds_HF_over_pi_err']:.4f} "
                  f"(L0={r['Ds_HF_L0_over_pi']:.4f}, L1={r['Ds_HF_L1_over_pi']:.4f})", flush=True)
            continue
        rec = run_hf_point(
            label, lat32, 14, t_l, tp_l, U_l, V_l, tperp, eps1_init=e_init,
            A0_meissner=0.35, n_steps_0=45, n_steps_A=55, n_samp_sr=95, diag_end=1.5e-2,
            n_chains_meas=16, n_samp_meas=200, measure_zero_field=True, seed=seed,
        )
        data["site32_4x4x2"][label] = rec
        save_data(data)

    # =========================================================================
    # PART B: LINEAR-RESPONSE A0-INVARIANCE CHECK (A0 = 0.20 vs 0.35) ON 32 SITES
    # =========================================================================
    lin_targets = [
        ("Control0_RungInsulator_3.5", 601),
        ("Arch1_La3Ni2O7_sym_1.5",     602),
        ("Arch3_TripleSynergy_tp+",    603),
        ("Arch4A_Kivelson_tp0.75",     604),
    ]
    for base_label, seed in lin_targets:
        key = f"{base_label}_A0_0.20"
        if key in data["linearity_checks_32"]:
            r = data["linearity_checks_32"][key]
            print(f"  [cached lin] {key}: Ds_HF={r['Ds_HF_over_pi']:.4f}+/-{r['Ds_HF_over_pi_err']:.4f}", flush=True)
            continue
        b = data["site32_4x4x2"][base_label]
        rec = run_hf_point(
            key, lat32, 14, tuple(b["t_layers"]), tuple(b["tp_layers"]),
            tuple(b["U_layers"]), tuple(b["V_layers"]), b["t_perp"],
            eps1_init=b["eps1"], skip_calib=True, A0_meissner=0.20,
            n_steps_0=0, n_steps_A=55, n_samp_sr=95, diag_end=1.5e-2,
            n_chains_meas=16, n_samp_meas=220, measure_zero_field=False, seed=seed,
        )
        data["linearity_checks_32"][key] = rec
        save_data(data)

    # =========================================================================
    # PART C: 48-SITE (6x4x2, N=48, n=42/48=0.875, exact delta=1/8) FINITE-SIZE SCALING
    # =========================================================================
    lat48 = BilayerLatticeVMC(6, 4, bc_x="PBC", bc_y="PBC")
    e_kiv4A = data["site32_4x4x2"]["Arch4A_Kivelson_tp0.75"]["eps1"]
    e_kiv4C = data["site32_4x4x2"]["Arch4C_Kivelson_PureU8_U0"]["eps1"]
    specs48 = [
        ("48site_Control0_RungInsulator", (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), ( 0.0,  0.0), 3.50, 0.0,     701),
        ("48site_La3Ni2O7_sym",           (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), ( 0.0,  0.0), 1.50, 0.0,     702),
        ("48site_BilayerSynergy",         (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (-1.0, -1.0), 1.50, 0.0,     703),
        ("48site_TripleSynergy",          (1.0, 1.0), (+0.2, +0.2), (8.0, 8.0), (-1.0, -1.0), 1.50, 0.0,     704),
        ("48site_Kivelson_tp0.75",        (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (-1.0,  0.0), 0.75, e_kiv4A, 705),
        ("48site_Kivelson_PureU8_U0",     (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), ( 0.0,  0.0), 0.75, e_kiv4C, 706),
    ]
    for label, t_l, tp_l, U_l, V_l, tperp, e_init, seed in specs48:
        if label in data["site48_6x4x2"]:
            r = data["site48_6x4x2"][label]
            print(f"  [cached 48] {label}: Ds_HF={r['Ds_HF_over_pi']:.4f}+/-{r['Ds_HF_over_pi_err']:.4f} "
                  f"(L0={r['Ds_HF_L0_over_pi']:.4f}, L1={r['Ds_HF_L1_over_pi']:.4f})", flush=True)
            continue
        rec = run_hf_point(
            label, lat48, 21, t_l, tp_l, U_l, V_l, tperp, eps1_init=e_init,
            A0_meissner=0.35, n_steps_0=45, n_steps_A=50, n_samp_sr=95, diag_end=2.0e-2,
            n_chains_meas=16, n_samp_meas=160, measure_zero_field=True, seed=seed,
        )
        data["site48_6x4x2"][label] = rec
        save_data(data)

    print("\nALL LAYER-RESOLVED HELLMANN-FEYNMAN MEISSNER 32 & 48-SITE SCANS COMPLETE ->", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
