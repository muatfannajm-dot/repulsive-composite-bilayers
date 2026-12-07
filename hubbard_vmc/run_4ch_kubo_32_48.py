"""
Phase 5: Zero-B-Field (q = 0) & Transverse (q_y = 2*pi/Ly) 4-Channel Layer-and-Hubbard-Band-
Resolved Variational Kubo-Backflow SU(2) Pfaffian mVMC Campaign on 32-Site (4x4x2) and
48-Site (6x4x2, exact delta = 1/8) Bilayers & Repulsive Kivelson Heterobilayers.

Uses 2-sublattice checkerboard tying (only 32-48 real F params -> ultra-tight convergence!)
at zero field A0 = 0, then measures BOTH:
  - Zero-B-field (q = (0,0,0)) 1-ch, 2-ch, and 4-ch Kubo-backflow stiffness D_c^(4ch)/pi
    (with layer decomposition L0, L1 and exact delete-1 jackknife error bars!)
  - Transverse Meissner (q = (0, 2*pi/Ly, 0)) 4-ch Kubo-backflow stiffness D_s^(4ch)/pi!

Includes strict half-filled Mott & Rung-Singlet Insulator null controls on BOTH 32 and 48 sites,
all 8 doped architectures on 32 sites, and all 6 doped architectures on 48 sites!
Saves incrementally to checkpoints/kubo_4ch_32_48.json.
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

IN_ZERO_PATH = os.path.join("checkpoints", "meissner_hf_32_48.json")
OUT_PATH = os.path.join("checkpoints", "kubo_4ch_32_48.json")


def load_data():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"site32_4x4x2": {}, "site48_6x4x2": {}}


def save_data(data):
    os.makedirs("checkpoints", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_4ch_architecture(
    label: str,
    lat: BilayerLatticeVMC,
    n_p: int,
    t_l, tp_l, U_l, V_l, eps1: float, tperp: float,
    n_steps_sr: int = 55,
    n_chains_kubo: int = 16,
    n_samp_kubo: int = 50,
    seed: int = 1201,
):
    t0 = time.perf_counter()
    tmap, tsign, n_f = make_heterobilayer_2sub_tying(lat, allow_y_stripe=False)
    vmc = ComplexPfaffianVMC(
        lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
        eps_layers=(0.0, eps1), t_perp=tperp, peierls_A0=0.0,
        n_beta=3, use_jastrow=True, opt_imag_F=False,
        F_tying_map=tmap, F_tying_sign=tsign, seed=seed,
    )
    vmc.set_F(init_complex_bilayer_F(
        lat, n_p, vmc.T_complex, vmc.eps_site,
        delta_rung=0.55 if tperp >= 2.5 else (0.35 if tperp >= 0.5 else 0.15),
        delta_d0=0.28, delta_d1=0.16 if U_l[1] < 2 else 0.28,
        m_afm0=0.32, m_afm1=0.05 if U_l[1] < 2 else 0.32, seed=seed,
    ).real)
    print(f"\n>>> [{label}] {lat.lx}x{lat.ly}x2 (N={lat.n_sites}, Ne={2*n_p}, U={U_l}, t'={tp_l}, V={V_l}, t_perp={tperp}, {vmc.n_params}p)", flush=True)
    vmc.optimize(
        n_steps=n_steps_sr, n_chains=8, n_samples_per_chain=90, burn_in_sweeps=4,
        lr_start=0.08, lr_end=0.010, diag_start=4e-2, diag_end=8e-3,
        max_fs_norm=0.06, print_every=25, avg_last=5,
    )
    obs_base = vmc.measure_observables(n_chains=12, n_samples_per_chain=120, burn_in_sweeps=8, compute_pairing=False)

    # 1. Zero-B-field (q = 0) 4-channel Kubo-backflow stiffness!
    res_q0 = measure_4ch_kubo_stiffness(
        vmc, alpha="x", q=(0.0, 0.0, 0.0), mode="cos",
        n_chains=n_chains_kubo, n_samples_per_chain=n_samp_kubo, burn_in_sweeps=8, rcond=5e-4,
    )
    # 2. Transverse Meissner (q = (0, 2*pi/Ly, 0)) 4-channel Kubo-backflow stiffness!
    q_meis = (0.0, 2.0 * math.pi / float(lat.ly), 0.0)
    res_qy = measure_4ch_kubo_stiffness(
        vmc, alpha="x", q=q_meis, mode="cos",
        n_chains=n_chains_kubo, n_samples_per_chain=n_samp_kubo, burn_in_sweeps=8, rcond=5e-4,
    )

    rec = {
        "label": label, "lattice": f"{lat.lx}x{lat.ly}x2", "N": lat.n_sites, "n_e": 2 * n_p,
        "t_layers": list(t_l), "tp_layers": list(tp_l), "U_layers": list(U_l), "V_layers": list(V_l),
        "t_perp": tperp, "eps1": eps1,
        "E0_per_site": obs_base["E_per_site"], "E0_per_site_err": obs_base["E_per_site_err"],
        "E0_var_per_site": obs_base["E_var_per_site"],
        "n_L0": obs_base["n_L0"], "n_L1": obs_base["n_L1"],
        "docc_L0": obs_base["docc_L0"], "docc_L1": obs_base["docc_L1"],
        "rung_S_dot_S": obs_base["rung_S_dot_S"],
        "q0": res_q0,
        "qy_meissner": res_qy,
        "elapsed_s": time.perf_counter() - t0,
    }
    print(f"  ==> [{label}] E0/N={rec['E0_per_site']:.5f} (var={rec['E0_var_per_site']:.3f}) | "
          f"n={rec['n_L0']:.3f}/{rec['n_L1']:.3f} | docc={rec['docc_L0']:.3f}/{rec['docc_L1']:.3f} | S.S={rec['rung_S_dot_S']:+.3f}", flush=True)
    print(f"      q=0 (B_z=0): K={res_q0['K_dia']:.4f} (L0={res_q0['K_dia_L0']:.3f}, L1={res_q0['K_dia_L1']:.3f}) | "
          f"1ch={res_q0['Ds_1ch']:+.4f} | 4ch={res_q0['Ds_4ch']:+.4f}+/-{res_q0['Ds_4ch_err']:.4f} "
          f"(L0={res_q0['Ds_4ch_L0']:+.4f}+/-{res_q0['Ds_4ch_L0_err']:.4f}, L1={res_q0['Ds_4ch_L1']:+.4f}+/-{res_q0['Ds_4ch_L1_err']:.4f})", flush=True)
    print(f"      q_y=2pi/Ly : K={res_qy['K_dia']:.4f} | 1ch={res_qy['Ds_1ch']:+.4f} | "
          f"4ch={res_qy['Ds_4ch']:+.4f}+/-{res_qy['Ds_4ch_err']:.4f} "
          f"(L0={res_qy['Ds_4ch_L0']:+.4f}, L1={res_qy['Ds_4ch_L1']:+.4f}) [{rec['elapsed_s']:.1f}s]", flush=True)
    return rec


def main():
    with open(IN_ZERO_PATH, "r", encoding="utf-8") as f:
        zero_data = json.load(f)
    data = load_data()

    lat32 = BilayerLatticeVMC(4, 4, bc_x="PBC", bc_y="PBC")
    lat48 = BilayerLatticeVMC(6, 4, bc_x="PBC", bc_y="PBC")

    # =========================================================================
    # PART A: 32-SITE (4x4x2) — 2 HALF-FILLED NULL CONTROLS + 8 DOPED ARCHS
    # =========================================================================
    specs32 = [
        ("Null0_HalfFilled_MottIns_1.5", 16, (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0), 0.0, 1.50, 1201),
        ("Null0_HalfFilled_RungIns_3.5", 16, (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0), 0.0, 3.50, 1202),
    ]
    for idx_k, (label, zrec) in enumerate(zero_data["site32_4x4x2"].items()):
        specs32.append((
            label, 14, tuple(zrec["t_layers"]), tuple(zrec["tp_layers"]),
            tuple(zrec["U_layers"]), tuple(zrec["V_layers"]), zrec["eps1"], zrec["t_perp"], 1210 + idx_k,
        ))

    for label, np_e, t_l, tp_l, U_l, V_l, eps1, tperp, seed in specs32:
        if label in data["site32_4x4x2"]:
            r = data["site32_4x4x2"][label]
            print(f"  [cached 32] {label}: q0_4ch={r['q0']['Ds_4ch']:+.4f}+/-{r['q0']['Ds_4ch_err']:.4f}, "
                  f"qy_4ch={r['qy_meissner']['Ds_4ch']:+.4f}+/-{r['qy_meissner']['Ds_4ch_err']:.4f}", flush=True)
            continue
        rec = run_4ch_architecture(
            label, lat32, np_e, t_l, tp_l, U_l, V_l, eps1, tperp,
            n_steps_sr=55, n_chains_kubo=16, n_samp_kubo=50, seed=seed,
        )
        data["site32_4x4x2"][label] = rec
        save_data(data)

    # =========================================================================
    # PART B: 48-SITE (6x4x2) — 1 HALF-FILLED MOTT NULL + 6 DOPED ARCHS (delta=1/8)
    # =========================================================================
    specs48 = [
        ("48site_Null0_HalfFilled_MottIns_1.5", 24, (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0), 0.0, 1.50, 1301),
    ]
    for idx_k, (label, zrec) in enumerate(zero_data["site48_6x4x2"].items()):
        specs48.append((
            label, 21, tuple(zrec["t_layers"]), tuple(zrec["tp_layers"]),
            tuple(zrec["U_layers"]), tuple(zrec["V_layers"]), zrec["eps1"], zrec["t_perp"], 1310 + idx_k,
        ))

    for label, np_e, t_l, tp_l, U_l, V_l, eps1, tperp, seed in specs48:
        if label in data["site48_6x4x2"]:
            r = data["site48_6x4x2"][label]
            print(f"  [cached 48] {label}: q0_4ch={r['q0']['Ds_4ch']:+.4f}+/-{r['q0']['Ds_4ch_err']:.4f}, "
                  f"qy_4ch={r['qy_meissner']['Ds_4ch']:+.4f}+/-{r['qy_meissner']['Ds_4ch_err']:.4f}", flush=True)
            continue
        rec = run_4ch_architecture(
            label, lat48, np_e, t_l, tp_l, U_l, V_l, eps1, tperp,
            n_steps_sr=50, n_chains_kubo=16, n_samp_kubo=32, seed=seed,
        )
        data["site48_6x4x2"][label] = rec
        save_data(data)

    print("\nALL 32-SITE & 48-SITE 4-CH KUBO-BACKFLOW SWEEPS COMPLETE ->", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
