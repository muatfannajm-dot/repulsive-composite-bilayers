"""
Phase 6B: Direct 32-Site (4x4x2, n = 28/32, exact delta = 1/8) SU(2) Pfaffian mVMC +
4-Channel Variational Kubo-Backflow Simulation of:
  (A) Realistic-U1 Repulsion Tolerance Curve (U1 = 0, 2, 4, 6 with U0 = 8, V = 0, t_perp = 0.75)
  (B) Top 5 Downfolded Real Oxide MBE Heterostructures + Direct-Contact A/B Falsification Control!

Measures BOTH:
  - Long-range d-wave pairing ODLRO (Pd_L0, Pd_L1, Pd_L01, P_perp at r_max = 2.83)
  - 4-Channel Kubo-Backflow zero-field charge stiffness Dc(q=0)/pi AND
    transverse Meissner superfluid stiffness Ds(q_y = pi/2)/pi (with exact L0/L1 breakdown!).

Saves incrementally to checkpoints/real_materials_32.json.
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

OUT_PATH = os.path.join("checkpoints", "real_materials_32.json")


def load_data():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"u1_tolerance_sweep": {}, "mbe_candidates_32": {}}


def save_data(data):
    os.makedirs("checkpoints", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def calibrate_eps1_general(
    lat: BilayerLatticeVMC, n_p: int, t_l, tp_l, U_l, V_l, tperp: float,
    eps1_init: float = 0.0, target_n0: float = 0.875, n_rounds: int = 4,
):
    if U_l[0] == U_l[1] and t_l[0] == t_l[1] and tp_l[0] == tp_l[1] and V_l[0] == V_l[1]:
        return 0.0
    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat, allow_y_stripe=False)
    eps1 = float(eps1_init)
    for rd in range(n_rounds):
        vmc = ComplexPfaffianVMC(
            lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
            eps_layers=(0.0, eps1), t_perp=tperp, peierls_A0=0.0,
            n_beta=3, use_jastrow=True, opt_imag_F=False,
            F_tying_map=tmap, F_tying_sign=tsign, seed=500 + rd,
        )
        vmc.set_F(init_complex_bilayer_F(
            lat, n_p, vmc.T_complex, vmc.eps_site,
            delta_rung=0.35, delta_d0=0.28, delta_d1=0.18 if U_l[1] < 3.0 else 0.25,
            m_afm0=0.30, m_afm1=0.05 if U_l[1] < 3.0 else 0.18, seed=500 + rd,
        ).real)
        vmc.optimize(
            n_steps=20, n_chains=8, n_samples_per_chain=60, burn_in_sweeps=3,
            lr_start=0.07, lr_end=0.015, diag_start=5e-2, diag_end=1.5e-2,
            max_fs_norm=0.06, print_every=0, avg_last=4,
        )
        obs = vmc.measure_observables(n_chains=8, n_samples_per_chain=70, burn_in_sweeps=5, compute_pairing=False)
        n0 = obs["n_L0"]
        print(f"    [calib rd {rd+1}] eps1={eps1:+.3f} -> n_L0={n0:.4f}, n_L1={obs['n_L1']:.4f}", flush=True)
        if abs(n0 - target_n0) < 0.020:
            break
        eps1 += 3.5 * (target_n0 - n0)
    return eps1


def run_material_point(
    label: str,
    lat: BilayerLatticeVMC,
    n_p: int,
    t_l, tp_l, U_l, V_l, tperp: float,
    eps1_init: float = 0.0,
    seed: int = 2101,
    n_steps_sr: int = 55,
    n_chains_kubo: int = 16,
    n_samp_kubo: int = 55,
):
    t0 = time.perf_counter()
    print(f"\n>>> [{label}] t={t_l}, t'={tp_l}, U={U_l}, V={V_l}, t_perp={tperp}", flush=True)
    eps1 = calibrate_eps1_general(
        lat, n_p, t_l, tp_l, U_l, V_l, tperp,
        eps1_init=eps1_init, target_n0=2.0 * n_p / float(lat.n_sites),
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
        delta_rung=0.35, delta_d0=0.28, delta_d1=0.18 if U_l[1] < 3.0 else 0.25,
        m_afm0=0.32, m_afm1=0.05 if U_l[1] < 3.0 else 0.18, seed=seed,
    ).real)
    vmc.optimize(
        n_steps=n_steps_sr, n_chains=8, n_samples_per_chain=90, burn_in_sweeps=4,
        lr_start=0.08, lr_end=0.010, diag_start=4e-2, diag_end=8e-3,
        max_fs_norm=0.06, print_every=25, avg_last=5,
    )
    # 1. Measure full pairing ODLRO at r_max = 2.83
    obs = vmc.measure_observables(
        n_chains=16, n_samples_per_chain=140, burn_in_sweeps=8, compute_pairing=True
    )
    # 2. Zero-B-field (q = 0) 4-channel Kubo-backflow stiffness
    res_q0 = measure_4ch_kubo_stiffness(
        vmc, alpha="x", q=(0.0, 0.0, 0.0), mode="cos",
        n_chains=n_chains_kubo, n_samples_per_chain=n_samp_kubo, burn_in_sweeps=8, rcond=5e-4,
    )
    # 3. Transverse Meissner (q_y = pi/2) 4-channel Kubo-backflow stiffness
    q_meis = (0.0, 2.0 * math.pi / float(lat.ly), 0.0)
    res_qy = measure_4ch_kubo_stiffness(
        vmc, alpha="x", q=q_meis, mode="cos",
        n_chains=n_chains_kubo, n_samples_per_chain=n_samp_kubo, burn_in_sweeps=8, rcond=5e-4,
    )

    rec = {
        "label": label,
        "lattice": f"{lat.lx}x{lat.ly}x2",
        "N": lat.n_sites,
        "n_e": 2 * n_p,
        "t_layers": list(t_l),
        "tp_layers": list(tp_l),
        "U_layers": list(U_l),
        "V_layers": list(V_l),
        "t_perp": tperp,
        "eps1": eps1,
        "E0_per_site": obs["E_per_site"],
        "E0_per_site_err": obs["E_per_site_err"],
        "E0_var_per_site": obs["E_var_per_site"],
        "n_L0": obs["n_L0"],
        "n_L1": obs["n_L1"],
        "docc_L0": obs["docc_L0"],
        "docc_L1": obs["docc_L1"],
        "rung_S_dot_S": obs["rung_S_dot_S"],
        "Pd_L0_rmax": obs["Pd_L0_rmax"],
        "Pd_L0_rmax_err": obs["Pd_L0_rmax_err"],
        "Pd_L1_rmax": obs["Pd_L1_rmax"],
        "Pd_L1_rmax_err": obs["Pd_L1_rmax_err"],
        "Pd_L01_rmax": obs["Pd_L01_rmax"],
        "Pd_L01_rmax_err": obs["Pd_L01_rmax_err"],
        "P_perp_rmax": obs["P_perp_rmax"],
        "P_perp_rmax_err": obs["P_perp_rmax_err"],
        "q0": res_q0,
        "qy_meissner": res_qy,
        "elapsed_s": time.perf_counter() - t0,
    }
    print(
        f"  ==> [{label}] n={rec['n_L0']:.3f}/{rec['n_L1']:.3f} | d={rec['docc_L0']:.3f}/{rec['docc_L1']:.3f} | "
        f"Pd(2.83)={rec['Pd_L0_rmax']:.4f}/{rec['Pd_L1_rmax']:.4f} | P_perp={rec['P_perp_rmax']:.4f}",
        flush=True,
    )
    print(
        f"      q=0: K={res_q0['K_dia']:.3f} ({res_q0['K_dia_L0']:.3f}/{res_q0['K_dia_L1']:.3f}) | "
        f"2ch={res_q0['Ds_2ch']:+.4f}+/-{res_q0['Ds_2ch_err']:.4f} | "
        f"4ch={res_q0['Ds_4ch']:+.4f}+/-{res_q0['Ds_4ch_err']:.4f}",
        flush=True,
    )
    print(
        f"      q_y: 2ch={res_qy['Ds_2ch']:+.4f}+/-{res_qy['Ds_2ch_err']:.4f} | "
        f"4ch={res_qy['Ds_4ch']:+.4f}+/-{res_qy['Ds_4ch_err']:.4f} "
        f"(L0={res_qy['Ds_4ch_L0']:+.3f}, L1={res_qy['Ds_4ch_L1']:+.3f}) [{rec['elapsed_s']:.1f}s]",
        flush=True,
    )
    return rec


def main():
    lat32 = BilayerLatticeVMC(4, 4, bc_x="PBC", bc_y="PBC")
    data = load_data()

    # =========================================================================
    # SWEEP A: REALISTIC-U1 REPULSION TOLERANCE CURVE (U0=8, V=0, t_perp=0.75)
    # Answers: How much U1 can a real oxide metallic bus have and still beat La3Ni2O7?
    # =========================================================================
    u1_specs = [
        ("U1_Sweep_U1_0.0", (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (0.0, 0.0), 0.75, +1.35, 2101),
        ("U1_Sweep_U1_2.0", (1.0, 1.0), (-0.2, +0.2), (8.0, 2.0), (0.0, 0.0), 0.75, +0.85, 2102),
        ("U1_Sweep_U1_4.0", (1.0, 1.0), (-0.2, +0.2), (8.0, 4.0), (0.0, 0.0), 0.75, +0.40, 2103),
        ("U1_Sweep_U1_6.0", (1.0, 1.0), (-0.2, +0.2), (8.0, 6.0), (0.0, 0.0), 0.75, +0.10, 2104),
    ]
    for label, t_l, tp_l, U_l, V_l, tperp, eps_init, seed in u1_specs:
        if label in data["u1_tolerance_sweep"]:
            r = data["u1_tolerance_sweep"][label]
            print(f"  [cached] {label}: q0_4ch={r['q0']['Ds_4ch']:+.4f}, qy_4ch={r['qy_meissner']['Ds_4ch']:+.4f}", flush=True)
            continue
        rec = run_material_point(label, lat32, 14, t_l, tp_l, U_l, V_l, tperp, eps1_init=eps_init, seed=seed)
        data["u1_tolerance_sweep"][label] = rec
        save_data(data)

    # =========================================================================
    # SWEEP B: TOP 5 REAL DOWNFOLDED MBE OXIDE HETEROSTRUCTURES + A/B CONTROL
    # All purely repulsive (V = (0, 0)) using exact downfolded DFT/cRPA ratios!
    # =========================================================================
    mbe_specs = [
        # 1. Flagship: LSCO(x=0.12) / 1-layer LaO-LaAlO3 spacer / LaNiO3 (wider L1 bandwidth t1=1.25!)
        ("MBE1_LSCO_LaNiO3_Spacer",          (1.00, 1.25), (-0.18, +0.15), (8.0, 3.2), (0.0, 0.0), 0.75, +0.60, 2201),
        # 1B. Experimental A/B Falsification Control: Direct LSCO/LaNiO3 contact (NO spacer, t_perp=1.45!)
        ("MBE1_LSCO_LaNiO3_Direct_Control",  (1.00, 1.25), (-0.18, +0.15), (8.0, 3.2), (0.0, 0.0), 1.45, +0.40, 2202),
        # 2. Same-chamber Nickelate Superlattice: (La3Ni2O7)_1 / (LaNiO3)_1 on SLAO
        ("MBE2_La3Ni2O7_LaNiO3_Superlattice",(1.00, 1.25), (-0.20, +0.12), (7.0, 3.0), (0.0, 0.0), 0.70, +0.45, 2203),
        # 3. Lowest-U1 Oxide Bus: CaCuO2 / Nb:SrTiO3 2DEG (U1=1.5, narrower t1=0.75)
        ("MBE3_CaCuO2_NbSTO_2DEG",           (1.00, 0.75), (-0.22, +0.19), (8.0, 1.5), (0.0, 0.0), 0.65, +0.90, 2204),
        # 4. 0.36% Lattice-Matched K2NiF4 Twin: CaCuO2 / Sr2RuO4 (t1=0.95, t'_1=+0.28, U1=4.0)
        ("MBE4_CaCuO2_Sr2RuO4_Twin",         (1.00, 0.95), (-0.22, +0.28), (8.0, 4.0), (0.0, 0.0), 0.60, +0.40, 2205),
        # 5. Bozovic-style All-Cuprate p-n Heterojunction: LSCO(x=0.12) / LCCO(x=0.15)
        ("MBE5_LSCO_LCCO_pn",                (1.00, 1.00), (-0.18, +0.22), (8.0, 4.8), (0.0, 0.0), 0.75, +0.25, 2206),
    ]
    for label, t_l, tp_l, U_l, V_l, tperp, eps_init, seed in mbe_specs:
        if label in data["mbe_candidates_32"]:
            r = data["mbe_candidates_32"][label]
            print(f"  [cached] {label}: q0_4ch={r['q0']['Ds_4ch']:+.4f}, qy_4ch={r['qy_meissner']['Ds_4ch']:+.4f}", flush=True)
            continue
        rec = run_material_point(label, lat32, 14, t_l, tp_l, U_l, V_l, tperp, eps1_init=eps_init, seed=seed)
        data["mbe_candidates_32"][label] = rec
        save_data(data)

    print("\nALL PHASE 6 REAL-MATERIAL & U1-TOLERANCE SIMULATIONS COMPLETE ->", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
