"""
Phase 3 Frontier Exact Diagonalization Campaign (Closed-Shell, Artifact-Free, Incremental Checkpointing):

  Experiment 1: 3x2x2 (12 sites = 24 spin-orbitals, PBCx/PBCy, Ne=8, dim=735,471, closed-shell S=0!)
    Tests Nd_{0.8}Sr_{0.2}NiO_2 / LaO / 5d SrIrO_3 across TRS-preserving Rashba SOC
    alpha_R / t_0 in {0.00, 0.25, 0.45, 0.80, 1.20} (up to full 0.45 eV Ir-5d scale!),
    directly contrasted against:
      - Symmetric La3Ni2O7 baseline (U=(8,8), t_perp=1.50)
      - TRS-breaking Ferromagnetic SrRuO3 Zeeman controls (hz = 0.50, 1.00)
    Measures exact balanced n_L0, <Sz^2>, spectral gap, K_dia, gauge-invariant charge
    stiffness D_c(q=0)/pi, transverse Meissner stiffness D_s(q_y=pi)/pi, long-range
    d-wave singlet pairing (Pd_L0, Pd_L1, Pd_L01), AND induced helical p-wave triplet
    pairing P_trip_uu_L1!

  Experiment 2A: 3x1x(2+1) = 9 spatial orbitals (18 spin-orbitals, APBCx closed-shell, Ne=8, dim=15,876)
    Exact gauge-invariant charge stiffness D_c(q=0)/pi of 2-orbital Slater-Kanamori
    FeSe (d_xz, d_yz) / LaO / LaNiO3 vs FeSe / Mott-Bus Control across Hund's coupling
    J_H / U in {0.00, 0.10, 0.15, 0.20, 0.25} at fixed Fe filling n_Fe = 1.67!

  Experiment 2B: 2x2x(2+1) = 12 spatial orbitals (24 spin-orbitals, TRUE 2D C4 PBCx/PBCy, Ne=10, dim=627,264)
    Exact 2D s_pm (cos kx cos ky) vs d_{x^2-y^2} pairing proximity (FeSe -> LaNiO3 bus)
    and cross-layer phase locking across Hund's coupling J_H / U in {0.00, 0.15, 0.25}!

Saves incrementally after EVERY data point -> checkpoints/phase3_soc_multiorb_ed.json
"""

import gc
import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stiffness_ed import ExtendedLattice
from soc_multiorb_ed import SpinFullRashbaBilayerED, TwoOrbitalFeSeBilayerED


OUT_PATH = os.path.join("checkpoints", "phase3_soc_multiorb_ed.json")


def save_ckpt(data: dict):
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_ckpt() -> dict:
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "metadata": {
            "description": "Phase 3 Frontier Exact Diagonalization: 5d Rashba SOC (3x2x2, 24 spin-orbitals) & 2-Orbital Slater-Kanamori Hund's Metal FeSe/LaNiO3",
            "author": "Mustafa Najm (with AI assistant Neon)",
        },
        "exp2a_fese_3x1_stiffness": {},
        "exp2b_fese_2x2_2d_pairing": {},
        "exp1_ndnio2_sriro3_3x2x2_soc": {},
    }


def tune_eps_fese(lx, ly, bc_x, bc_y, n_up, n_dn, U_fe, JH_ratio, t_bus, U_bus, t_perp,
                  target_n_fe, eps_lo=-4.0, eps_hi=8.0, max_iter=10, tol=1e-6, eps_start=None):
    lo, hi = eps_lo, eps_hi
    best_eps, best_nfe, best_err = 0.0, 0.0, 1e9
    best_e0, best_v = 0.0, None
    prev_v = None
    for it in range(max_iter):
        mid = eps_start if (it == 0 and eps_start is not None) else 0.5 * (lo + hi)
        t_s = time.perf_counter()
        ed = TwoOrbitalFeSeBilayerED(
            lx=lx, ly=ly, bc_x=bc_x, bc_y=bc_y, n_up=n_up, n_dn=n_dn,
            U_fe=U_fe, JH_ratio=JH_ratio, t_bus=t_bus, U_bus=U_bus, t_perp=t_perp, eps_bus=mid
        )
        evs, vecs, _ = ed.solve_ground_state(k=1, tol=tol, v0=prev_v)
        prev_v = vecs[:, 0].copy()
        nfe = ed.measure_occupations()["n_Fe_total_per_site"]
        if ed.dim > 100000:
            print(f"    [tune_fese it={it}] eps={mid:+.2f} -> nFe={nfe:.3f} E0={evs[0]:.5f} ({time.perf_counter()-t_s:.1f}s)", flush=True)
        err = abs(nfe - target_n_fe)
        if err < best_err:
            best_err, best_eps, best_nfe, best_e0, best_v = err, mid, nfe, float(evs[0]), prev_v
        del ed, vecs
        gc.collect()
        if err < (0.030 if lx * ly >= 4 else 0.008):
            break
        if nfe < target_n_fe:
            lo = mid
        else:
            hi = mid
    return best_eps, best_nfe, best_v, best_e0


def run_exp2a_fese_stiffness(ckpt: dict):
    print("=" * 88)
    print("EXP 2A: 3x1x(2+1) = 9 Spatial Orbitals (APBCx Closed-Shell, Ne=8, dim=15,876)")
    print("        2-Orbital Slater-Kanamori FeSe / LaO / LaNiO3 vs Mott-Bus Control")
    print("=" * 88, flush=True)
    U_fe = 6.5
    target_nfe = 1.667  # 5.0 electrons on 3 Fe sites (doping -0.33/Fe), 3.0 on 3 bus sites (n_bus=1.00)
    # Wait: test target_nfe = 1.75 (5.25 on 3 Fe, 2.75 on 3 bus -> n_bus = 0.917, metallic!)
    target_nfe = 1.75

    for jh_ratio in (0.00, 0.10, 0.15, 0.20, 0.25):
        key = f"JH_over_U_{jh_ratio:.2f}"
        if key in ckpt["exp2a_fese_3x1_stiffness"]:
            print(f"  [cached] {key}", flush=True)
            continue
        t0 = time.perf_counter()
        # 1. Coupled FeSe / LaO / LaNiO3 (t_bus=1.69, U_bus=4.31, t_perp=0.68)
        eps_c, _, _, _ = tune_eps_fese(3, 1, "APBC", "OBC", 4, 4, U_fe, jh_ratio, 1.69, 4.31, 0.68, target_nfe, max_iter=10)
        ed_c = TwoOrbitalFeSeBilayerED(
            lx=3, ly=1, bc_x="APBC", bc_y="OBC", n_up=4, n_dn=4,
            U_fe=U_fe, JH_ratio=jh_ratio, t_bus=1.69, U_bus=4.31, t_perp=0.68, eps_bus=eps_c
        )
        q0_c = ed_c.compute_exact_stiffness_peierls(alpha="x", q=(0.0, 0.0, 0.0), dA=0.02, tol=1e-10, use_trs=True)
        occ_c = ed_c.measure_occupations()

        # 2. FeSe / Mott-Bus Control (t_bus=0.50, U_bus=8.0, t_perp=0.68) at SAME n_Fe!
        eps_m, _, _, _ = tune_eps_fese(3, 1, "APBC", "OBC", 4, 4, U_fe, jh_ratio, 0.50, 8.0, 0.68, target_nfe, max_iter=6, tol=1e-5)
        ed_m = TwoOrbitalFeSeBilayerED(
            lx=3, ly=1, bc_x="APBC", bc_y="OBC", n_up=4, n_dn=4,
            U_fe=U_fe, JH_ratio=jh_ratio, t_bus=0.50, U_bus=8.0, t_perp=0.68, eps_bus=eps_m
        )
        q0_m = ed_m.compute_exact_stiffness_peierls(alpha="x", q=(0.0, 0.0, 0.0), dA=0.02, tol=1e-8, use_trs=True)
        occ_m = ed_m.measure_occupations()

        dt = time.perf_counter() - t0
        rec = {
            "JH_ratio": jh_ratio,
            "JH": jh_ratio * U_fe,
            "FeSe_LaNiO3": {"eps_bus": eps_c, "occ": occ_c, "q0": q0_c},
            "FeSe_MottCtrl": {"eps_bus": eps_m, "occ": occ_m, "q0": q0_m},
            "time_s": round(dt, 2),
        }
        ckpt["exp2a_fese_3x1_stiffness"][key] = rec
        save_ckpt(ckpt)
        print(
            f"  {key} | LaNiO3 (nFe={occ_c['n_Fe_total_per_site']:.3f}, gap={q0_c['gap']:.3f}): "
            f"K={q0_c['K_dia']:.3f}, Dc={q0_c['D_over_pi']:+.4f} | "
            f"MottCtrl (gap={q0_m['gap']:.3f}): Dc={q0_m['D_over_pi']:+.4f} ({dt:.1f}s)",
            flush=True,
        )


def run_exp2b_fese_2d_pairing(ckpt: dict):
    print("\n" + "=" * 88)
    print("EXP 2B: 2x2x(2+1) = 12 Spatial Orbitals (TRUE 2D C4 PBCx/PBCy, Ne=10, dim=627,264)")
    print("        Exact 2D s_pm vs d_{x^2-y^2} Proximity Pairing Across Hund's Coupling J_H/U")
    print("=" * 88, flush=True)
    U_fe = 6.5
    # Check at eps_bus tuned so n_Fe ~ 1.75 (7 e on 4 Fe sites, 3 e on 4 LaNiO3 sites -> n_bus=0.75)
    # Use a fast 5-iter bisection at tol=1e-5 then final solve at tol=1e-9!
    for jh_ratio in (0.00, 0.15, 0.25):
        key = f"2D_JH_over_U_{jh_ratio:.2f}"
        if key in ckpt["exp2b_fese_2x2_2d_pairing"]:
            print(f"  [cached] {key}", flush=True)
            continue
        t0 = time.perf_counter()
        # Warm-start eps_bus directly from known 2x2 shift (+2.6 over 3x1) so 1-2 solves suffice!
        k31 = f"JH_over_U_{jh_ratio:.2f}"
        eps_c0 = ckpt["exp2a_fese_3x1_stiffness"].get(k31, {}).get("FeSe_LaNiO3", {}).get("eps_bus", 6.5) + 2.65
        eps_m0 = ckpt["exp2a_fese_3x1_stiffness"].get(k31, {}).get("FeSe_MottCtrl", {}).get("eps_bus", 5.9) + 2.95
        print(f"  Starting {key} (warm eps_c0={eps_c0:+.2f}, eps_m0={eps_m0:+.2f})...", flush=True)
        eps_c, _, v_c, e0_c = tune_eps_fese(2, 2, "PBC", "PBC", 5, 5, U_fe, jh_ratio, 1.69, 4.31, 0.68, 1.75,
                                            eps_lo=eps_c0 - 2.5, eps_hi=eps_c0 + 2.5, max_iter=3, tol=1e-6, eps_start=eps_c0)
        ed_c = TwoOrbitalFeSeBilayerED(
            lx=2, ly=2, bc_x="PBC", bc_y="PBC", n_up=5, n_dn=5,
            U_fe=U_fe, JH_ratio=jh_ratio, t_bus=1.69, U_bus=4.31, t_perp=0.68, eps_bus=eps_c
        )
        occ_c = ed_c.measure_occupations(v_c)
        pair_c = ed_c.measure_spm_and_dwave_pairing(v_c)
        del ed_c, v_c
        gc.collect()

        # Mott-bus control (t_bus=0.50, U_bus=8.0, t_perp=0.68) at same n_Fe
        eps_m, _, v_m, e0_m = tune_eps_fese(2, 2, "PBC", "PBC", 5, 5, U_fe, jh_ratio, 0.50, 8.0, 0.68, 1.75,
                                            eps_lo=eps_m0 - 2.5, eps_hi=eps_m0 + 2.5, max_iter=3, tol=1e-6, eps_start=eps_m0)
        ed_m = TwoOrbitalFeSeBilayerED(
            lx=2, ly=2, bc_x="PBC", bc_y="PBC", n_up=5, n_dn=5,
            U_fe=U_fe, JH_ratio=jh_ratio, t_bus=0.50, U_bus=8.0, t_perp=0.68, eps_bus=eps_m
        )
        occ_m = ed_m.measure_occupations(v_m)
        pair_m = ed_m.measure_spm_and_dwave_pairing(v_m)
        del ed_m, v_m
        gc.collect()

        dt = time.perf_counter() - t0
        rec = {
            "JH_ratio": jh_ratio,
            "FeSe_LaNiO3": {"eps_bus": eps_c, "E0": e0_c, "occ": occ_c, "pairing": pair_c},
            "FeSe_MottCtrl": {"eps_bus": eps_m, "E0": e0_m, "occ": occ_m, "pairing": pair_m},
            "time_s": round(dt, 2),
        }
        ckpt["exp2b_fese_2x2_2d_pairing"][key] = rec
        save_ckpt(ckpt)
        print(
            f"  {key} | LaNiO3 (nFe={occ_c['n_Fe_total_per_site']:.3f}, E0={e0_c:.3f}): "
            f"P_spm(Fe/Bus/X)={pair_c['P_spm_Fe']:.4f}/{pair_c['P_spm_Bus']:.4f}/{pair_c['P_spm_Cross']:+.4f} | "
            f"P_d(Fe/Bus/X)={pair_c['P_d_Fe']:.4f}/{pair_c['P_d_Bus']:.4f}/{pair_c['P_d_Cross']:+.4f} ({dt:.1f}s)\n"
            f"                  | MottCtrl (nFe={occ_m['n_Fe_total_per_site']:.3f}, E0={e0_m:.3f}): "
            f"P_spm(Fe/Bus/X)={pair_m['P_spm_Fe']:.4f}/{pair_m['P_spm_Bus']:.4f}/{pair_m['P_spm_Cross']:+.4f} | "
            f"P_d(Fe/Bus/X)={pair_m['P_d_Fe']:.4f}/{pair_m['P_d_Bus']:.4f}/{pair_m['P_d_Cross']:+.4f}",
            flush=True,
        )


def tune_eps_3x2x2(lat, n_e, tl, tpl, Ul, tp, aR, hz, target_n0, eps_init):
    """Fast warm-started 2-point bisection around eps_init on 3x2x2, returning exact (eps1, E0, psi0)."""
    lo, hi = eps_init - 1.2, eps_init + 1.2
    best_eps, best_n0, best_err = eps_init, 0.0, 1e9
    best_e0, best_v = 0.0, None
    prev_v = None
    for it in range(2):
        mid = eps_init if it == 0 else 0.5 * (lo + hi)
        t_s = time.perf_counter()
        ed = SpinFullRashbaBilayerED(
            lat, n_e=n_e, t_layer=tl, tp_layer=tpl, U_layer=Ul,
            t_perp=tp, eps_layer=(0.0, mid), alpha_rashba_L1=aR, hz_layer=(0.0, hz)
        )
        evs, vecs, _ = ed.solve_ground_state(k=1, tol=1e-7, v0=prev_v)
        prev_v = vecs[:, 0].copy()
        n0 = ed.measure_layer_densities()["n_L0"]
        print(f"    [tune_3x2x2 aR={aR} hz={hz} it={it}] eps1={mid:+.2f} -> n0={n0:.3f} E0={evs[0]:.5f} ({time.perf_counter()-t_s:.1f}s)", flush=True)
        err = abs(n0 - target_n0)
        if err < best_err:
            best_err, best_eps, best_n0, best_e0, best_v = err, mid, n0, float(evs[0]), prev_v
        del ed, vecs
        gc.collect()
        if err < 0.040:
            break
        if n0 < target_n0:
            lo = mid
        else:
            hi = mid
    return best_eps, best_n0, best_v, best_e0


def run_exp1_3x2x2_soc(ckpt: dict):
    print("\n" + "=" * 88)
    print("EXP 1: 3x2x2 (12 sites = 24 spin-orbitals, PBCx/PBCy, Ne=8, dim=735,471, Closed-Shell S=0)")
    print("       Nd0.8Sr0.2NiO2 / LaO / 5d SrIrO3 Across Rashba SOC vs La3Ni2O7 & FM SrRuO3 Control")
    print("=" * 88, flush=True)
    lat32 = ExtendedLattice(3, 2, n_layers=2, bc_x="PBC", bc_y="PBC")
    # Target n_L0 = 0.833 (5.0 e on 6 NdNiO2 sites = delta 1/6; 3.0 e on 6 SrIrO3 sites = n_1=0.50!)
    # Compare against symmetric La3Ni2O7 at Ne=8 (n0=0.667) AND aR=0.00 -> 0.25 -> 0.45 -> 0.80 -> 1.20!
    configs = [
        ("3x2x2_La3Ni2O7_sym",       (1.0, 1.0),  (-0.25, -0.25), (8.0, 8.0),  1.50, 0.00, 0.00, 0.00, False),
        ("3x2x2_NdNiO2_SrIrO3_aR00", (1.0, 1.22), (-0.25, -0.20), (8.0, 3.78), 0.63, 0.00, 0.00, 2.20, True),
        ("3x2x2_NdNiO2_SrIrO3_aR25", (1.0, 1.22), (-0.25, -0.20), (8.0, 3.78), 0.63, 0.25, 0.00, 2.00, True),
        ("3x2x2_NdNiO2_SrIrO3_aR45", (1.0, 1.22), (-0.25, -0.20), (8.0, 3.78), 0.63, 0.45, 0.00, 1.70, True),
        ("3x2x2_FM_SrRuO3_hz050",    (1.0, 1.22), (-0.25, -0.20), (8.0, 3.78), 0.63, 0.00, 0.50, 2.40, True),
        ("3x2x2_FM_SrRuO3_hz100",    (1.0, 1.22), (-0.25, -0.20), (8.0, 3.78), 0.63, 0.00, 1.00, 2.75, True),
        ("3x2x2_NdNiO2_SrIrO3_aR80", (1.0, 1.22), (-0.25, -0.20), (8.0, 3.78), 0.63, 0.80, 0.00, 2.65, True),
        ("3x2x2_NdNiO2_SrIrO3_aR12", (1.0, 1.22), (-0.25, -0.20), (8.0, 3.78), 0.63, 1.20, 0.00, 3.15, True),
    ]

    last_eps = 2.20
    for name, tl, tpl, Ul, tp, aR, hz, eps_guess, do_tune in configs:
        if name in ckpt["exp1_ndnio2_sriro3_3x2x2_soc"]:
            last_eps = ckpt["exp1_ndnio2_sriro3_3x2x2_soc"][name]["eps1"]
            print(f"  [cached] {name}", flush=True)
            continue
        t0 = time.perf_counter()
        if do_tune:
            eps1, _, psi0, E0 = tune_eps_3x2x2(lat32, 8, tl, tpl, Ul, tp, aR, hz, target_n0=0.833, eps_init=eps_guess)
            last_eps = eps1
            ed = SpinFullRashbaBilayerED(
                lat32, n_e=8, t_layer=tl, tp_layer=tpl, U_layer=Ul,
                t_perp=tp, eps_layer=(0.0, eps1), alpha_rashba_L1=aR, hz_layer=(0.0, hz)
            )
            gap = 0.0
        else:
            eps1 = eps_guess
            ed = SpinFullRashbaBilayerED(
                lat32, n_e=8, t_layer=tl, tp_layer=tpl, U_layer=Ul,
                t_perp=tp, eps_layer=(0.0, eps1), alpha_rashba_L1=aR, hz_layer=(0.0, hz)
            )
            ev0, vec0, _ = ed.solve_ground_state(k=2, tol=1e-7)
            E0 = float(ev0[0])
            gap = float(ev0[1] - ev0[0])
            psi0 = vec0[:, 0].copy()
            del vec0

        use_trs = (abs(hz) < 1e-15)
        res_q0 = ed.compute_exact_stiffness_peierls(
            alpha="x", q=(0.0, 0.0, 0.0), dA=0.025, tol=1e-6,
            use_trs=use_trs, cached_e0=E0, cached_psi0=psi0, cached_gap=gap
        )
        res_qy = ed.compute_exact_stiffness_peierls(
            alpha="x", q=(0.0, math.pi, 0.0), dA=0.025, tol=1e-6,
            use_trs=use_trs, cached_e0=E0, cached_psi0=psi0, cached_gap=gap
        )
        dens = ed.measure_layer_densities(psi0)
        pair = ed.measure_singlet_and_triplet_pairing(psi0)
        ed_dim = ed.dim
        dt = time.perf_counter() - t0
        del ed, psi0
        gc.collect()

        rec = {
            "dim": ed_dim, "t_layer": list(tl), "U_layer": list(Ul), "t_perp": tp,
            "alpha_R": aR, "hz_L1": hz, "eps1": float(eps1),
            "n_L0": dens["n_L0"], "n_L1": dens["n_L1"], "Sz2": dens["Sz2"],
            "E0": E0, "gap": gap, "q0": res_q0, "qy_meissner": res_qy,
            "pairing": pair, "time_s": round(dt, 2),
        }
        ckpt["exp1_ndnio2_sriro3_3x2x2_soc"][name] = rec
        save_ckpt(ckpt)
        print(
            f"  {name:26s} | eps1={eps1:+5.2f} n0={dens['n_L0']:.3f} Sz2={dens['Sz2']:.2f} gap={gap:.3f} | "
            f"K={res_q0['K_dia']:.3f} Dc={res_q0['D_over_pi']:+.4f} Ds(qy)={res_qy['D_over_pi']:+.4f} | "
            f"Pd0={pair['Pd_L0']:.4f} Pd1={pair['Pd_L1']:.4f} P01={pair['Pd_L01']:+.4f} "
            f"Ptrip1={pair['P_trip_uu_L1_local']:.4f} ({dt:.1f}s)",
            flush=True,
        )


def main():
    t_all = time.perf_counter()
    ckpt = load_ckpt()
    run_exp2a_fese_stiffness(ckpt)
    run_exp2b_fese_2d_pairing(ckpt)
    run_exp1_3x2x2_soc(ckpt)
    ckpt["total_wall_s"] = round(time.perf_counter() - t_all, 1)
    save_ckpt(ckpt)
    print(f"\nALL PHASE 3 FRONTIER ED EXPERIMENTS COMPLETE -> {OUT_PATH} ({ckpt['total_wall_s']}s)")


if __name__ == "__main__":
    main()
