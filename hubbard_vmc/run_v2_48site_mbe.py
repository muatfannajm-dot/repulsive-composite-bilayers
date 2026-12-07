"""
Version 2.0 Campaign: 48-Site (6x4x2, N = 48, Ne = 42, Exact Hole Doping delta = 1/8, r_max = 3.61)
Direct Verification of Top Real-Material Oxide MBE Superlattices & Scale-Invariant Diagonally-
Preconditioned 4-Channel Kubo-Backflow Stiffness!

Runs 5 decisive purely repulsive (V = (0, 0)) 48-site architectures:
  1. 48site_MBE1_LSCO_LaNiO3_Spacer    : LSCO(x=0.12) / LaO-LaAlO3 / LaNiO3 (t=(1,1.25), U=(8,3.2), t_perp=0.75)
  2. 48site_MBE1_LSCO_LaNiO3_Direct    : Direct LSCO / LaNiO3 (t=(1,1.25), U=(8,3.2), t_perp=1.45)
  3. 48site_MBE2_La3Ni2O7_LaNiO3_Direct: (La3Ni2O7)_1 / (LaNiO3)_1 on SLAO (t=(1,1.25), U=(7,3.0), t_perp=1.25)
  4. 48site_MBE5_LSCO_LCCO_pn          : All-cuprate p-n LSCO / LCCO (t=(1,1), t'=(-0.18,+0.22), U=(8,4.8), t_perp=0.75)
  5. 48site_Kivelson_PureU8_U0_Precond : Pure Repulsive U=(8,0), V=0 with diagonal preconditioning D^{-1} M D^{-1}!

Measures BOTH:
  - Full long-range d-wave ODLRO (Pd_L0, Pd_L1, Pd_L01, P_perp out to r_max = 3.61)
  - Scale-invariant diagonally preconditioned 1ch, 2ch, and 4ch Kubo-backflow stiffness at BOTH
    q = 0 (zero-B charge stiffness) and q_y = pi/2 (transverse Meissner stiffness)!

Saves incrementally to checkpoints/v2_48site_mbe.json.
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
from kubo_4ch_vmc import measure_4ch_kubo_stiffness

OUT_PATH = os.path.join("checkpoints", "v2_48site_mbe.json")


def load_data():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"site48_real_mbe": {}}


def save_data(data):
    os.makedirs("checkpoints", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def calibrate_eps1_48(lat: BilayerLatticeVMC, n_p: int, t_l, tp_l, U_l, V_l, tperp: float,
                      eps1_init: float = 0.0, target_n0: float = 0.875, n_rounds: int = 3):
    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat, allow_y_stripe=False)
    eps1 = float(eps1_init)
    for rd in range(n_rounds):
        vmc = ComplexPfaffianVMC(
            lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
            eps_layers=(0.0, eps1), t_perp=tperp, peierls_A0=0.0,
            n_beta=3, use_jastrow=True, opt_imag_F=False,
            F_tying_map=tmap, F_tying_sign=tsign, seed=3100 + rd,
        )
        vmc.set_F(init_complex_bilayer_F(
            lat, n_p, vmc.T_complex, vmc.eps_site,
            delta_rung=0.35, delta_d0=0.28, delta_d1=0.18 if U_l[1] < 3.0 else 0.25,
            m_afm0=0.30, m_afm1=0.05 if U_l[1] < 3.0 else 0.18, seed=3100 + rd,
        ).real)
        vmc.optimize(
            n_steps=18, n_chains=8, n_samples_per_chain=55, burn_in_sweeps=3,
            lr_start=0.07, lr_end=0.015, diag_start=5e-2, diag_end=1.5e-2,
            max_fs_norm=0.06, print_every=0, avg_last=4,
        )
        obs = vmc.measure_observables(n_chains=8, n_samples_per_chain=60, burn_in_sweeps=5, compute_pairing=False)
        n0 = obs["n_L0"]
        print(f"    [calib48 rd {rd+1}] eps1={eps1:+.3f} -> n_L0={n0:.4f}, n_L1={obs['n_L1']:.4f}", flush=True)
        if abs(n0 - target_n0) < 0.025:
            break
        eps1 += 3.5 * (target_n0 - n0)
    return eps1


def run_48site_mbe(
    label: str,
    lat: BilayerLatticeVMC,
    t_l, tp_l, U_l, V_l, tperp: float,
    eps1_init: float,
    seed: int = 3201,
    n_steps_sr: int = 48,
    n_chains_kubo: int = 16,
    n_samp_kubo: int = 50,
    rcond_precond: float = 5e-3,
):
    t0 = time.perf_counter()
    n_p = 21  # Ne = 42 / 48 -> exact delta = 1/8
    print(f"\n>>> [{label}] 6x4x2 (N=48, Ne=42) t={t_l}, t'={tp_l}, U={U_l}, t_perp={tperp}", flush=True)
    eps1 = calibrate_eps1_48(lat, n_p, t_l, tp_l, U_l, V_l, tperp, eps1_init=eps1_init, target_n0=0.875)

    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat, allow_y_stripe=False)
    vmc = ComplexPfaffianVMC(
        lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
        eps_layers=(0.0, eps1), t_perp=tperp, peierls_A0=0.0,
        n_beta=3, use_jastrow=True, opt_imag_F=False,
        F_tying_map=tmap, F_tying_sign=tsign, seed=seed,
    )
    vmc.set_F(init_complex_bilayer_F(
        lat, n_p, vmc.T_complex, vmc.eps_site,
        delta_rung=0.35, delta_d0=0.28, delta_d1=0.18 if U_l[1] < 3.0 else 0.25,
        m_afm0=0.32, m_afm1=0.05 if U_l[1] < 3.0 else 0.18, seed=seed,
    ).real)
    vmc.optimize(
        n_steps=n_steps_sr, n_chains=8, n_samples_per_chain=85, burn_in_sweeps=4,
        lr_start=0.08, lr_end=0.010, diag_start=4e-2, diag_end=8e-3,
        max_fs_norm=0.06, print_every=24, avg_last=5,
    )

    # 1. Long-range d-wave pairing ODLRO up to r_max = 3.61
    obs = vmc.measure_observables(
        n_chains=16, n_samples_per_chain=110, burn_in_sweeps=8, compute_pairing=True
    )
    # 2. Diagonally preconditioned 4-channel Kubo-backflow at q = 0 (B_z = 0)
    res_q0 = measure_4ch_kubo_stiffness(
        vmc, alpha="x", q=(0.0, 0.0, 0.0), mode="cos",
        n_chains=n_chains_kubo, n_samples_per_chain=n_samp_kubo, burn_in_sweeps=8, rcond=rcond_precond,
    )
    # 3. Diagonally preconditioned 4-channel Kubo-backflow at q_y = pi/2 (Meissner)
    q_meis = (0.0, 2.0 * math.pi / float(lat.ly), 0.0)
    res_qy = measure_4ch_kubo_stiffness(
        vmc, alpha="x", q=q_meis, mode="cos",
        n_chains=n_chains_kubo, n_samples_per_chain=n_samp_kubo, burn_in_sweeps=8, rcond=rcond_precond,
    )

    rec = {
        "label": label, "lattice": "6x4x2", "N": 48, "n_e": 42,
        "t_layers": list(t_l), "tp_layers": list(tp_l), "U_layers": list(U_l), "V_layers": list(V_l),
        "t_perp": tperp, "eps1": eps1, "precond_rcond": rcond_precond,
        "E0_per_site": obs["E_per_site"], "E0_per_site_err": obs["E_per_site_err"],
        "E0_var_per_site": obs["E_var_per_site"],
        "n_L0": obs["n_L0"], "n_L1": obs["n_L1"],
        "docc_L0": obs["docc_L0"], "docc_L1": obs["docc_L1"],
        "rung_S_dot_S": obs["rung_S_dot_S"],
        "rmax": obs["rmax"],
        "Pd_L0_rmax": obs["Pd_L0_rmax"], "Pd_L0_rmax_err": obs["Pd_L0_rmax_err"],
        "Pd_L1_rmax": obs["Pd_L1_rmax"], "Pd_L1_rmax_err": obs["Pd_L1_rmax_err"],
        "Pd_L01_rmax": obs["Pd_L01_rmax"], "Pd_L01_rmax_err": obs["Pd_L01_rmax_err"],
        "P_perp_rmax": obs["P_perp_rmax"], "P_perp_rmax_err": obs["P_perp_rmax_err"],
        "Pd_L0_by_r": obs["Pd_L0_by_r"], "Pd_L1_by_r": obs["Pd_L1_by_r"], "P_perp_by_r": obs["P_perp_by_r"],
        "q0": res_q0, "qy_meissner": res_qy,
        "elapsed_s": time.perf_counter() - t0,
    }
    print(
        f"  ==> [{label}] n={rec['n_L0']:.3f}/{rec['n_L1']:.3f} | d={rec['docc_L0']:.3f}/{rec['docc_L1']:.3f} | "
        f"Pd(3.61)={rec['Pd_L0_rmax']:.4f}+/-{rec['Pd_L0_rmax_err']:.4f} / "
        f"{rec['Pd_L1_rmax']:.4f}+/-{rec['Pd_L1_rmax_err']:.4f} | P_perp={rec['P_perp_rmax']:.4f}",
        flush=True,
    )
    print(
        f"      q=0 (precond): K={res_q0['K_dia']:.3f} ({res_q0['K_dia_L0']:.3f}/{res_q0['K_dia_L1']:.3f}) | "
        f"1ch={res_q0['Ds_1ch']:+.4f} | 2ch={res_q0['Ds_2ch']:+.4f}+/-{res_q0['Ds_2ch_err']:.4f} | "
        f"4ch={res_q0['Ds_4ch']:+.4f}+/-{res_q0['Ds_4ch_err']:.4f}",
        flush=True,
    )
    print(
        f"      q_y (precond): 2ch={res_qy['Ds_2ch']:+.4f}+/-{res_qy['Ds_2ch_err']:.4f} | "
        f"4ch={res_qy['Ds_4ch']:+.4f}+/-{res_qy['Ds_4ch_err']:.4f} "
        f"(L0={res_qy['Ds_4ch_L0']:+.3f}, L1={res_qy['Ds_4ch_L1']:+.3f}) [{rec['elapsed_s']:.1f}s]",
        flush=True,
    )
    return rec


def main():
    lat48 = BilayerLatticeVMC(6, 4, bc_x="PBC", bc_y="PBC")
    data = load_data()

    specs = [
        ("48site_MBE1_LSCO_LaNiO3_Direct",    (1.00, 1.25), (-0.18, +0.15), (8.0, 3.2), (0.0, 0.0), 1.45, +0.85, 3201),
        ("48site_MBE1_LSCO_LaNiO3_Spacer",    (1.00, 1.25), (-0.18, +0.15), (8.0, 3.2), (0.0, 0.0), 0.75, +0.60, 3202),
        ("48site_MBE2_La3Ni2O7_LaNiO3_Direct",(1.00, 1.25), (-0.20, +0.12), (7.0, 3.0), (0.0, 0.0), 1.25, +0.65, 3203),
        ("48site_MBE5_LSCO_LCCO_pn",          (1.00, 1.00), (-0.18, +0.22), (8.0, 4.8), (0.0, 0.0), 0.75, +0.25, 3204),
        ("48site_Kivelson_PureU8_U0_Precond", (1.00, 1.00), (-0.20, +0.20), (8.0, 0.0), (0.0, 0.0), 0.75, +1.05, 3205),
    ]
    for label, t_l, tp_l, U_l, V_l, tperp, eps_init, seed in specs:
        if label in data["site48_real_mbe"]:
            r = data["site48_real_mbe"][label]
            print(f"  [cached 48] {label}: q0_4ch={r['q0']['Ds_4ch']:+.4f}, qy_4ch={r['qy_meissner']['Ds_4ch']:+.4f}", flush=True)
            continue
        rec = run_48site_mbe(label, lat48, t_l, tp_l, U_l, V_l, tperp, eps1_init=eps_init, seed=seed)
        data["site48_real_mbe"][label] = rec
        save_data(data)

    print("\nALL V2.0 48-SITE REAL-MBE & PRECONDITIONED KUBO SWEEPS COMPLETE ->", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
