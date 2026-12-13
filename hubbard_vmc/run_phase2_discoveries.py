"""
Phase 7B: Direct Quantum Many-Body Verification of Top Never-Tested FormalGen Cross-Family
Discoveries on 32 Sites (4x4x2) and Top Champions on 48 Sites (6x4x2, exact delta = 1/8).

Uses our v2.0 scale-invariant diagonally preconditioned (D^{-1} M D^{-1}) 4-Channel
Hubbard-Band-Resolved Kubo-Backflow SU(2) Pfaffian mVMC engine (kubo_4ch_vmc.py) with
ZERO artificial attraction (V = (0, 0) purely repulsive)!

Saves incrementally to checkpoints/phase2_discoveries.json.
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
from run_real_materials_32 import calibrate_eps1_general

OUT_PATH = os.path.join("checkpoints", "phase2_discoveries.json")


def load_data():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"site32_novel": {}, "site48_novel": {}}


def save_data(data):
    os.makedirs("checkpoints", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_novel_point(
    label: str,
    lat: BilayerLatticeVMC,
    n_p: int,
    t_l, tp_l, U_l, V_l, tperp: float,
    eps1_init: float,
    seed: int,
    n_steps_sr: int = 50,
    n_chains_kubo: int = 16,
    n_samp_kubo: int = 50,
    rcond_precond: float = 5e-3,
):
    t0 = time.perf_counter()
    target_n0 = 2.0 * n_p / float(lat.n_sites)
    print(f"\n>>> [{label}] {lat.lx}x{lat.ly}x2 (N={lat.n_sites}, Ne={2*n_p}) t={t_l}, t'={tp_l}, U={U_l}, t_perp={tperp}", flush=True)
    eps1 = calibrate_eps1_general(
        lat, n_p, t_l, tp_l, U_l, V_l, tperp,
        eps1_init=eps1_init, target_n0=target_n0, n_rounds=4,
    )

    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat, allow_y_stripe=False)
    vmc = ComplexPfaffianVMC(
        lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
        eps_layers=(0.0, eps1), t_perp=tperp, peierls_A0=0.0,
        n_beta=3, use_jastrow=True, opt_imag_F=False,
        F_tying_map=tmap, F_tying_sign=tsign, seed=seed,
    )
    vmc.set_F(init_complex_bilayer_F(
        lat, n_p, vmc.T_complex, vmc.eps_site,
        delta_rung=0.32, delta_d0=0.28, delta_d1=0.18 if U_l[1] < 3.5 else 0.24,
        m_afm0=0.30 if U_l[0] > 4.0 else 0.05, m_afm1=0.05 if U_l[1] < 3.5 else 0.16, seed=seed,
    ).real)
    vmc.optimize(
        n_steps=n_steps_sr, n_chains=8, n_samples_per_chain=85, burn_in_sweeps=4,
        lr_start=0.08, lr_end=0.010, diag_start=4e-2, diag_end=8e-3,
        max_fs_norm=0.06, print_every=25, avg_last=5,
    )

    obs = vmc.measure_observables(
        n_chains=16, n_samples_per_chain=120, burn_in_sweeps=8, compute_pairing=True
    )
    res_q0 = measure_4ch_kubo_stiffness(
        vmc, alpha="x", q=(0.0, 0.0, 0.0), mode="cos",
        n_chains=n_chains_kubo, n_samples_per_chain=n_samp_kubo, burn_in_sweeps=8, rcond=rcond_precond,
    )
    q_meis = (0.0, 2.0 * math.pi / float(lat.ly), 0.0)
    res_qy = measure_4ch_kubo_stiffness(
        vmc, alpha="x", q=q_meis, mode="cos",
        n_chains=n_chains_kubo, n_samples_per_chain=n_samp_kubo, burn_in_sweeps=8, rcond=rcond_precond,
    )

    rec = {
        "label": label, "lattice": f"{lat.lx}x{lat.ly}x2", "N": lat.n_sites, "n_e": 2 * n_p,
        "t_layers": list(t_l), "tp_layers": list(tp_l), "U_layers": list(U_l), "V_layers": list(V_l),
        "t_perp": tperp, "eps1": eps1,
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
        "q0": res_q0, "qy_meissner": res_qy,
        "elapsed_s": time.perf_counter() - t0,
    }
    print(
        f"  ==> [{label}] n={rec['n_L0']:.3f}/{rec['n_L1']:.3f} | d={rec['docc_L0']:.3f}/{rec['docc_L1']:.3f} | "
        f"Pd(rmax)={rec['Pd_L0_rmax']:.4f}+/-{rec['Pd_L0_rmax_err']:.4f} / "
        f"{rec['Pd_L1_rmax']:.4f}+/-{rec['Pd_L1_rmax_err']:.4f} | P_perp={rec['P_perp_rmax']:.4f}",
        flush=True,
    )
    print(
        f"      q=0 (precond): K={res_q0['K_dia']:.3f} ({res_q0['K_dia_L0']:.3f}/{res_q0['K_dia_L1']:.3f}) | "
        f"2ch={res_q0['Ds_2ch']:+.4f} | 4ch={res_q0['Ds_4ch']:+.4f}+/-{res_q0['Ds_4ch_err']:.4f}",
        flush=True,
    )
    print(
        f"      q_y (precond): 2ch={res_qy['Ds_2ch']:+.4f} | "
        f"4ch={res_qy['Ds_4ch']:+.4f}+/-{res_qy['Ds_4ch_err']:.4f} "
        f"(L0={res_qy['Ds_4ch_L0']:+.3f}, L1={res_qy['Ds_4ch_L1']:+.3f}) [{rec['elapsed_s']:.1f}s]",
        flush=True,
    )
    return rec


def main():
    lat32 = BilayerLatticeVMC(4, 4, bc_x="PBC", bc_y="PBC")
    lat48 = BilayerLatticeVMC(6, 4, bc_x="PBC", bc_y="PBC")
    data = load_data()

    # =========================================================================
    # PART A: 32-SITE DIRECT QUANTUM VERIFICATION OF TOP 6 FORMALGEN WINNERS
    # =========================================================================
    specs32 = [
        # Rank 1 (86.8, 0.34% strain): Bi-2212 / 1-u.c. LaO-LAO / LaNiO3
        ("P2_Bi2212_LaO_LaNiO3",    (1.00, 1.42), (-0.30, +0.17), (8.5, 3.63), (0.0, 0.0), 0.76, +0.65, 4101),
        # Rank 5 (79.9, 0.13% strain!): Infinite-layer NdNiO2 / LaO-LAO / 5d SrIrO3
        ("P2_NdNiO2_LaO_SrIrO3",    (1.00, 1.22), (-0.25, +0.17), (8.1, 3.78), (0.0, 0.0), 0.63, +0.55, 4102),
        # Rank 6 (79.9, 0.38% strain, same STO substrate!): NdNiO2 / 1-u.c. STO / Nb:STO 2DEG
        ("P2_NdNiO2_STO_NbSTO",     (1.00, 0.89), (-0.25, +0.22), (8.1, 1.78), (0.0, 0.0), 0.52, +0.90, 4103),
        # Rank 8 (78.3, 0.00% zero strain!): CaCuO2 / LaO / 4d Paramagnetic CaRuO3
        ("P2_CaCuO2_LaO_CaRuO3",    (1.00, 1.18), (-0.22, +0.21), (8.0, 4.20), (0.0, 0.0), 0.63, +0.45, 4104),
        # Rank 11 (77.7, -0.05 eV dPhi, Fe-chalc + 3d metal!): FeSe(1uc) / LaO / LaNiO3
        ("P2_FeSe_LaO_LaNiO3",      (1.00, 1.69), (+0.15, +0.20), (6.5, 4.31), (0.0, 0.0), 0.68, +0.10, 4105),
        # Control comparison (Rank 3 repulsive null test: MgB2 has small U0=1.5 -> checks if V=0 pairs!)
        ("P2_MgB2_hBN_Graphene_V0", (1.00, 3.86), (+0.15, +0.19), (1.5, 0.57), (0.0, 0.0), 0.57, +0.05, 4106),
    ]
    for label, t_l, tp_l, U_l, V_l, tperp, eps_init, seed in specs32:
        if label in data["site32_novel"]:
            r = data["site32_novel"][label]
            print(f"  [cached 32] {label}: q0_4ch={r['q0']['Ds_4ch']:+.4f}, qy_4ch={r['qy_meissner']['Ds_4ch']:+.4f}", flush=True)
            continue
        rec = run_novel_point(label, lat32, 14, t_l, tp_l, U_l, V_l, tperp, eps1_init=eps_init, seed=seed)
        data["site32_novel"][label] = rec
        save_data(data)

    # =========================================================================
    # PART B: 48-SITE SCALING OF THE TOP 2 NOVEL DISCOVERIES (exact delta = 1/8)
    # =========================================================================
    specs48 = [
        ("48site_P2_Bi2212_LaO_LaNiO3", (1.00, 1.42), (-0.30, +0.17), (8.5, 3.63), (0.0, 0.0), 0.76, +0.65, 4201),
        ("48site_P2_NdNiO2_LaO_SrIrO3", (1.00, 1.22), (-0.25, +0.17), (8.1, 3.78), (0.0, 0.0), 0.63, +0.55, 4202),
    ]
    for label, t_l, tp_l, U_l, V_l, tperp, eps_init, seed in specs48:
        if label in data["site48_novel"]:
            r = data["site48_novel"][label]
            print(f"  [cached 48] {label}: q0_4ch={r['q0']['Ds_4ch']:+.4f}, qy_4ch={r['qy_meissner']['Ds_4ch']:+.4f}", flush=True)
            continue
        rec = run_novel_point(
            label, lat48, 21, t_l, tp_l, U_l, V_l, tperp, eps1_init=eps_init, seed=seed,
            n_steps_sr=48, n_chains_kubo=16, n_samp_kubo=50,
        )
        data["site48_novel"][label] = rec
        save_data(data)

    print("\nALL PHASE 2 FORMALGEN-DISCOVERY SIMULATIONS COMPLETE ->", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
