"""
Phase 3 Step 5: Large-Scale 32-Site SU(2) S=0 Pfaffian mVMC Phase-Coherence Optimization.

Directly scales the two frontier 2026 high-Tc mechanisms to 32 sites (n = 28/32 = 0.875, U/t = 8):
  Experiment 1: 4x8 PBC Single-Layer Extended t-t'-U-V Hubbard
                Head-to-head competition between Stripe (p4_stripe_afm) and Uniform d-wave SC
                across V/t in {0.0, -0.5, -1.0, -1.5, -2.0} at t'=-0.2, plus (t'=0.0, V=-1.0).
                Tracks stripe melting S(3pi/4,pi) & N(pi/2,0), Phase Separation N(pi/4,0),
                long-range d-wave pairing P_d(r) & Phi_xy(r), and 1-step Superfluid Stiffness D_s^(1)/pi.

  Experiment 2: 4x4x2 Bilayer Hubbard (32 sites, La3Ni2O7-inspired, 2026 63 K thin-film breakthrough)
                Sweeps t_perp/t in {0.0, 0.75, 1.5, 2.5, 3.5} at (t'=-0.2, V=0.0)
                plus the Bilayer + Phonon-Attraction Synergy point (t'=-0.2, t_perp=1.5, V=-1.0).
                Tracks interlayer rung-singlet pairing P_perp(r), intralayer P_d(r),
                rung spin correlation <S_0 . S_1>, and 1-step Meissner Superfluid Stiffness D_s^(1)/pi.

Saves incrementally after every single point to checkpoints/stiffness_32site_vmc.json.
"""

import json
import math
import os
import time
import numpy as np

from lattice import Lattice
from meanfield import build_bdg_pairing_matrix
from sublattice import make_p4_stripe_tying, make_uniform_2sub_tying
from stiffness_vmc import (
    BilayerLatticeVMC,
    ExtendedPfaffianVMC,
    make_bilayer_2sub_tying,
    init_bilayer_pairing_F,
)

OUT_PATH = os.path.join("checkpoints", "stiffness_32site_vmc.json")


def load_results():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "exp1_4x8_extended_UV": {},
        "exp2_4x4x2_bilayer": {},
    }


def save_results(data):
    os.makedirs("checkpoints", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _run_4x8_point(lat: Lattice, tp: float, V: float, seed_base: int = 100):
    """
    Compete p4_stripe_afm (Stripe+SC) vs 2sub_dwave (Uniform d-wave SC)
    at U=8, n=28/32=0.875 using exact SU(2) S=0 (n_beta=3) Pfaffian mVMC,
    then measure full observables + 1-step Superfluid Stiffness on the winner.
    """
    U = 8.0
    n_p = 14

    tmap_st, _ = make_p4_stripe_tying(lat, pi_phase_shift=True)
    tmap_un, _ = make_uniform_2sub_tying(lat)

    # Candidate A: Stripe + d-wave (p4_stripe_afm, 129 params)
    vmc_st = ExtendedPfaffianVMC(
        lat, n_p, n_p, t=1.0, tp=tp, U=U, V=V, n_beta=3,
        use_jastrow=True, use_dh=True, opt_F=True,
        F_tying_map=tmap_st, seed=seed_base,
    )
    F_st = build_bdg_pairing_matrix(
        lat, n_p, n_p, t=1.0, tp_eff=tp, delta_d=0.25,
        stripe_period=4, m_stripe=0.45, v_cdw=0.25, seed=seed_base,
    )
    vmc_st.set_F(F_st)
    vmc_st.g_gutz = 1.0
    print(f"  [Stripe p4] Optimizing 4x8 (tp={tp:+.2f}, V={V:+.2f}, {vmc_st.n_params}p, SU(2) nb=3)...", flush=True)
    vmc_st.optimize(
        n_steps=40, n_chains=8, n_samples_per_chain=65, burn_in_sweeps=4,
        lr_start=0.08, lr_end=0.015, diag_start=3e-2, diag_end=4e-3,
        max_fs_norm=0.08, print_every=20, avg_last=8,
    )
    obs_st = vmc_st.measure_observables(
        n_chains=12, n_samples_per_chain=100, burn_in_sweeps=8, compute_pairing=False
    )

    # Candidate B: Uniform d-wave SC + AFM (2sub_dwave, 53 params)
    vmc_un = ExtendedPfaffianVMC(
        lat, n_p, n_p, t=1.0, tp=tp, U=U, V=V, n_beta=3,
        use_jastrow=True, use_dh=True, opt_F=True,
        F_tying_map=tmap_un, seed=seed_base + 17,
    )
    F_un = build_bdg_pairing_matrix(
        lat, n_p, n_p, t=1.0, tp_eff=tp, delta_d=0.35, m_afm=0.35, seed=seed_base + 17,
    )
    vmc_un.set_F(F_un)
    vmc_un.g_gutz = 1.0
    print(f"  [Uniform d] Optimizing 4x8 (tp={tp:+.2f}, V={V:+.2f}, {vmc_un.n_params}p, SU(2) nb=3)...", flush=True)
    vmc_un.optimize(
        n_steps=40, n_chains=8, n_samples_per_chain=65, burn_in_sweeps=4,
        lr_start=0.08, lr_end=0.015, diag_start=3e-2, diag_end=4e-3,
        max_fs_norm=0.08, print_every=20, avg_last=8,
    )
    obs_un = vmc_un.measure_observables(
        n_chains=12, n_samples_per_chain=100, burn_in_sweeps=8, compute_pairing=False
    )

    e_st, e_st_err = obs_st["E_per_site"], obs_st["E_per_site_err"]
    e_un, e_un_err = obs_un["E_per_site"], obs_un["E_per_site_err"]
    if e_st <= e_un:
        winner_name = "stripe_p4"
        winner = vmc_st
    else:
        winner_name = "uniform_dwave"
        winner = vmc_un

    print(f"  >>> Winner at (tp={tp:+.2f}, V={V:+.2f}): {winner_name} "
          f"(Stripe={e_st:.5f}+/-{e_st_err:.5f} vs Uniform={e_un:.5f}+/-{e_un_err:.5f}, "
          f"dE={(e_un - e_st)*1e3:+.2f} m t/site)", flush=True)

    # Full measurement (pairing + S(q) + N(q) + Superfluid Stiffness) on winner
    obs_w = winner.measure_observables(
        n_chains=12, n_samples_per_chain=120, burn_in_sweeps=10, compute_pairing=True
    )
    # 1-step Transverse Meissner stiffness along x (q_y = 2*pi/4 = pi/2) & y (q_x = 2*pi/8 = pi/4) & Drude (q=0)
    st_dsx = winner.measure_stiffness_1step(
        alpha="x", q=(0.0, 2.0 * math.pi / 4.0, 0.0),
        n_chains=12, n_samples_per_chain=60, burn_in_sweeps=6,
    )
    st_dsy = winner.measure_stiffness_1step(
        alpha="y", q=(2.0 * math.pi / 8.0, 0.0, 0.0),
        n_chains=12, n_samples_per_chain=60, burn_in_sweeps=6,
    )
    st_drx = winner.measure_stiffness_1step(
        alpha="x", q=(0.0, 0.0, 0.0),
        n_chains=12, n_samples_per_chain=60, burn_in_sweeps=6,
    )

    Sq = np.array(obs_w["S_q"])
    Nq = np.array(obs_w["N_q"])
    # On 4x8: qx_idx = 0..7 (0, pi/4, pi/2, 3pi/4, pi, ...), qy_idx = 0..3 (0, pi/2, pi, 3pi/2)
    rec = {
        "tp": tp,
        "V": V,
        "U": U,
        "winner": winner_name,
        "E_stripe": e_st,
        "E_stripe_err": e_st_err,
        "E_uniform": e_un,
        "E_uniform_err": e_un_err,
        "dE_uniform_minus_stripe_milli_t": (e_un - e_st) * 1e3,
        "E_per_site": obs_w["E_per_site"],
        "E_per_site_err": obs_w["E_per_site_err"],
        "E_var_per_site": obs_w["E_var_per_site"],
        "double_occ": obs_w["double_occ"],
        "S_total_sq": obs_w["S_total_sq"],
        "S_total_sq_err": obs_w["S_total_sq_err"],
        "S_3pi4_pi": float(Sq[3, 2]),
        "S_pi_pi": float(Sq[4, 2]),
        "N_pi2_0_stripe": float(Nq[2, 0]),
        "N_pi4_0_PS": float(Nq[1, 0]),
        "N_0_pi2": float(Nq[0, 1]),
        "P_d_by_r": obs_w["P_d_by_r"],
        "P_d_err_by_r": obs_w["P_d_err_by_r"],
        "Phi_xy_by_r": obs_w["Phi_xy_by_r"],
        "Phi_xy_err_by_r": obs_w["Phi_xy_err_by_r"],
        "stiffness_Dsx": st_dsx,
        "stiffness_Dsy": st_dsy,
        "stiffness_Drude_x": st_drx,
    }
    print(f"    Winner Obs: E/N={rec['E_per_site']:.5f}+/-{rec['E_per_site_err']:.5f}, "
          f"<S^2>={rec['S_total_sq']:.4f}, S(3pi/4,pi)={rec['S_3pi4_pi']:.3f}, "
          f"N(pi/2,0)={rec['N_pi2_0_stripe']:.3f}, N_PS(pi/4,0)={rec['N_pi4_0_PS']:.3f}", flush=True)
    print(f"    Pairing: Pd(4)={obs_w['P_d_by_r'].get('4.0', 0):.5f}, "
          f"Pd(4.47)={obs_w['P_d_by_r'].get('4.472136', 0):.5f}, "
          f"Phi_xy(4.47)={obs_w['Phi_xy_by_r'].get('4.472136', 0):.5f}", flush=True)
    print(f"    Stiffness: K_dia_x={st_dsx['K_dia']:.4f}, Ds_x^(1)/pi={st_dsx['D_over_pi_1step']:.4f}+/-{st_dsx['D_over_pi_1step_err']:.4f}, "
          f"Ds_y^(1)/pi={st_dsy['D_over_pi_1step']:.4f}+/-{st_dsy['D_over_pi_1step_err']:.4f}, "
          f"Drude_x^(1)/pi={st_drx['D_over_pi_1step']:.4f}", flush=True)
    return rec


def run_exp1_4x8(data):
    print("=" * 84, flush=True)
    print("EXP 1: 4x8 PBC Extended t-t'-U-V (N=32, U=8, n=0.875) — Stripe Melting vs Phase Sep", flush=True)
    print("=" * 84, flush=True)
    lat = Lattice(8, 4, bc_x="PBC", bc_y="PBC")
    points = [
        (-0.2,  0.0, 101),
        (-0.2, -1.0, 103),
        (-0.2, -1.5, 104),
        (-0.2, -2.0, 105),
        ( 0.0, -1.0, 106),
        ( 0.2,  0.0, 107),
        ( 0.2, -1.0, 108),
    ]
    for tp, V, seed in points:
        key = f"tp={tp:+.2f}_V={V:+.2f}"
        if key in data["exp1_4x8_extended_UV"]:
            r = data["exp1_4x8_extended_UV"][key]
            print(f"  [cached] {key}: winner={r['winner']}, E/N={r['E_per_site']:.5f}, "
                  f"Ds_x1={r['stiffness_Dsx']['D_over_pi_1step']:.4f}", flush=True)
            continue
        t0 = time.perf_counter()
        rec = _run_4x8_point(lat, tp=tp, V=V, seed_base=seed)
        rec["total_elapsed_s"] = time.perf_counter() - t0
        data["exp1_4x8_extended_UV"][key] = rec
        save_results(data)


def run_exp2_4x4x2_bilayer(data):
    print("\n" + "=" * 84, flush=True)
    print("EXP 2: 4x4x2 Bilayer Hubbard (N=32, U=8, n=0.875, La3Ni2O7-inspired)", flush=True)
    print("=" * 84, flush=True)
    lat = BilayerLatticeVMC(4, 4, bc_x="PBC", bc_y="PBC")
    tmap, tsign, n_f = make_bilayer_2sub_tying(lat)
    print(f"  Bilayer 4x4x2: N={lat.n_sites}, Jastrow classes={lat.n_jastrow_classes}, tied F params={n_f}", flush=True)

    points = [
        ("tperp=0.00_V=0.00", -0.2, 0.0,  0.0, 201),
        ("tperp=0.75_V=0.00", -0.2, 0.75, 0.0, 202),
        ("tperp=1.50_V=0.00", -0.2, 1.50, 0.0, 203),
        ("tperp=2.50_V=0.00", -0.2, 2.50, 0.0, 204),
        ("tperp=3.50_V=0.00", -0.2, 3.50, 0.0, 205),
        ("synergy_tperp=1.50_V=-1.00", -0.2, 1.50, -1.0, 206),
    ]

    U = 8.0
    n_p = 14
    for key, tp, tperp, V, seed in points:
        if key in data["exp2_4x4x2_bilayer"]:
            r = data["exp2_4x4x2_bilayer"][key]
            print(f"  [cached] {key}: E/N={r['E_per_site']:.5f}, rung_S.S={r['rung_S_dot_S']:.4f}, "
                  f"Ds1={r['stiffness_Ds_inplane']['D_over_pi_1step']:.4f}", flush=True)
            continue

        t0 = time.perf_counter()
        vmc = ExtendedPfaffianVMC(
            lat, n_p, n_p, t=1.0, tp=tp, t_perp=tperp, U=U, V=V, n_beta=3,
            use_jastrow=True, use_dh=True, opt_F=True,
            F_tying_map=tmap, F_tying_sign=tsign, seed=seed,
        )
        drung = 0.50 if tperp >= 0.5 else 0.05
        F_init = init_bilayer_pairing_F(
            lat, n_p, t=1.0, tp=tp, t_perp=tperp,
            delta_rung=drung, delta_d=0.30, m_afm=0.30, seed=seed,
        )
        vmc.set_F(F_init)
        vmc.g_gutz = 1.0
        print(f"\n  Optimizing 4x4x2 Bilayer {key} ({vmc.n_params}p, SU(2) nb=3)...", flush=True)
        vmc.optimize(
            n_steps=45, n_chains=8, n_samples_per_chain=65, burn_in_sweeps=4,
            lr_start=0.08, lr_end=0.015, diag_start=3e-2, diag_end=4e-3,
            max_fs_norm=0.08, print_every=15, avg_last=8,
        )
        obs = vmc.measure_observables(
            n_chains=12, n_samples_per_chain=120, burn_in_sweeps=10, compute_pairing=True
        )
        # In-plane transverse Meissner stiffness (q_y = 2*pi/4 = pi/2), Interlayer stiffness (q_z = pi), & Drude (q=0)
        st_in = vmc.measure_stiffness_1step(
            alpha="x", q=(0.0, 2.0 * math.pi / 4.0, 0.0),
            n_chains=12, n_samples_per_chain=60, burn_in_sweeps=6,
        )
        st_lay = vmc.measure_stiffness_1step(
            alpha="x", q=(0.0, 0.0, math.pi),
            n_chains=12, n_samples_per_chain=60, burn_in_sweeps=6,
        )
        st_dr = vmc.measure_stiffness_1step(
            alpha="x", q=(0.0, 0.0, 0.0),
            n_chains=12, n_samples_per_chain=60, burn_in_sweeps=6,
        )

        Sq = np.array(obs["S_q"])
        Nq = np.array(obs["N_q"])
        pp_keys = sorted(obs["P_perp_by_r"].keys(), key=lambda s: float(s))
        pd_keys = sorted(obs["P_d_by_r"].keys(), key=lambda s: float(s))

        rec = {
            "tp": tp,
            "t_perp": tperp,
            "V": V,
            "U": U,
            "E_per_site": obs["E_per_site"],
            "E_per_site_err": obs["E_per_site_err"],
            "E_var_per_site": obs["E_var_per_site"],
            "double_occ": obs["double_occ"],
            "S_total_sq": obs["S_total_sq"],
            "S_total_sq_err": obs["S_total_sq_err"],
            "rung_S_dot_S": obs["rung_S_dot_S"],
            "rung_S_dot_S_err": obs["rung_S_dot_S_err"],
            "S_pi_pi": float(Sq[2, 2]),
            "N_qmin": float(Nq[1, 0]),
            "P_perp_rmax": obs["P_perp_by_r"][pp_keys[-1]],
            "P_perp_rmax_err": obs["P_perp_err_by_r"][pp_keys[-1]],
            "P_perp_by_r": obs["P_perp_by_r"],
            "P_perp_err_by_r": obs["P_perp_err_by_r"],
            "P_d_rmax": obs["P_d_by_r"][pd_keys[-1]],
            "P_d_by_r": obs["P_d_by_r"],
            "P_d_err_by_r": obs["P_d_err_by_r"],
            "Phi_xy_by_r": obs["Phi_xy_by_r"],
            "stiffness_Ds_inplane": st_in,
            "stiffness_Ds_layer": st_lay,
            "stiffness_Drude": st_dr,
            "total_elapsed_s": time.perf_counter() - t0,
        }
        data["exp2_4x4x2_bilayer"][key] = rec
        save_results(data)

        print(f"    Result {key}: E/N={rec['E_per_site']:.5f}+/-{rec['E_per_site_err']:.5f}, "
              f"<S^2>={rec['S_total_sq']:.4f}, rung_S.S={rec['rung_S_dot_S']:.4f}", flush=True)
        print(f"    Pairing: P_perp(rmax={pp_keys[-1]})={rec['P_perp_rmax']:.5f}+/-{rec['P_perp_rmax_err']:.5f}, "
              f"P_d(rmax={pd_keys[-1]})={rec['P_d_rmax']:.5f}", flush=True)
        print(f"    Stiffness: K_dia={st_in['K_dia']:.4f}, Ds_in^(1)/pi={st_in['D_over_pi_1step']:.4f}+/-{st_in['D_over_pi_1step_err']:.4f}, "
              f"Ds_lay^(1)/pi={st_lay['D_over_pi_1step']:.4f}, Drude^(1)/pi={st_dr['D_over_pi_1step']:.4f}", flush=True)


if __name__ == "__main__":
    data = load_results()
    run_exp2_4x4x2_bilayer(data)
    run_exp1_4x8(data)
    print("\nALL 32-SITE STIFFNESS OPTIMIZATION SWEEPS COMPLETE ->", OUT_PATH, flush=True)
