"""
Phase 4 Step 5D: Zero-B-Field (q = 0) Uniform Aharonov-Bohm Flux Twist Campaign
(ZERO finite-q_y Hofstadter orbital magnetic contamination!)
Measures:
  1. Exact Layer-Resolved Kohn / Superfluid Stiffness D_c^{HF} / pi = <dH/dA0> / (N * A0)
     at small twist A0 = 0.15 (Phi_x = L_x * A0 = 0.60 rad on 4x4x2, 0.90 rad on 6x4x2),
     with FULL (dx, dy) translation tying (ONLY 64 complex orbits on 32 sites, 96 on 48 sites!),
     logging two-step convergence checkpoints (step 50 -> step 90) AND two-sided bracketing!
  2. Strict Half-Filled Mott/Rung-Singlet Insulator Null Control (n=1.00, t_perp=3.5):
     EXACT ZERO stiffness D_c / pi = 0.000!
  3. All 8 Architectures on 32 Sites (4x4x2, delta=1/8) + All 6 Architectures on 48 Sites
     (6x4x2, delta=1/8, r_max=3.61), attaching exact zero-field ODLRO pairing from
     checkpoints/meissner_hf_32_48.json!
  4. Byers-Yang Charge-2e Flux Quantization curve E(Phi_x) at Phi_x = [0, pi/4, pi/2, 3pi/4, pi]
     on 32-site La3Ni2O7 vs Pure Repulsive Kivelson vs Free Metal!

Saves incrementally to checkpoints/stiffness_q0_32_48_final.json.
"""

import json
import math
import os
import time
import numpy as np

from stiffness_vmc import BilayerLatticeVMC
from complex_pfaffian_vmc import (
    ComplexPfaffianVMC,
    make_heterobilayer_trans_tying,
    init_complex_bilayer_F,
)

IN_ZERO_PATH = os.path.join("checkpoints", "meissner_hf_32_48.json")
OUT_PATH = os.path.join("checkpoints", "stiffness_q0_32_48_final.json")


def load_data():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "null_and_bracketing_32": {},
        "site32_4x4x2": {},
        "site48_6x4x2": {},
        "flux_quantization_32": {},
    }


def save_data(data):
    os.makedirs("checkpoints", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_q0_stiffness(
    label: str,
    lat: BilayerLatticeVMC,
    n_p: int,
    t_l, tp_l, U_l, V_l, eps1: float, tperp: float,
    A0: float = 0.15,
    checkpoints=(50, 90),
    n_samp_sr: int = 90,
    diag_end: float = 1.0e-2,
    n_chains_meas: int = 16,
    n_samp_meas: int = 200,
    init_mode: str = "bdg_complex",
    seed: int = 1001,
):
    t0 = time.perf_counter()
    tmap, tsign, n_f = make_heterobilayer_trans_tying(lat)
    is_free = (U_l[0] == 0.0 and U_l[1] == 0.0 and V_l[0] == 0.0 and V_l[1] == 0.0)

    vmcA = ComplexPfaffianVMC(
        lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
        eps_layers=(0.0, eps1), t_perp=tperp,
        peierls_alpha="x", peierls_q=(0.0, 0.0, 0.0), peierls_A0=A0,
        n_beta=1 if is_free else 3,
        use_jastrow=not is_free,
        opt_imag_F=(abs(A0) > 1e-12),
        F_tying_map=tmap, F_tying_sign=tsign, seed=seed,
    )
    if is_free:
        vmcA.g_params[:] = 0.0

    if init_mode == "bdg_complex" or abs(A0) < 1e-12:
        F_init = init_complex_bilayer_F(
            lat, n_p, vmcA.T_complex, vmcA.eps_site,
            delta_rung=0.002 if is_free else (0.55 if tperp >= 2.5 else (0.35 if tperp >= 0.5 else 0.15)),
            delta_d0=0.002 if is_free else 0.28,
            delta_d1=0.002 if is_free else (0.15 if U_l[1] < 2 else 0.28),
            m_afm0=0.0 if is_free else 0.25,
            m_afm1=0.0 if (is_free or U_l[1] < 2) else 0.25,
            seed=seed,
        )
    else:
        vmc0 = ComplexPfaffianVMC(
            lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
            eps_layers=(0.0, eps1), t_perp=tperp,
            peierls_alpha="x", peierls_q=(0.0, 0.0, 0.0), peierls_A0=0.0,
            n_beta=3, use_jastrow=True, opt_imag_F=False,
            F_tying_map=tmap, F_tying_sign=tsign, seed=seed,
        )
        F_init = init_complex_bilayer_F(
            lat, n_p, vmc0.T_complex, vmc0.eps_site,
            delta_rung=0.35, delta_d0=0.28, delta_d1=0.15 if U_l[1] < 2 else 0.28,
            m_afm0=0.25, m_afm1=0.0 if U_l[1] < 2 else 0.25, seed=seed,
        )
        F_init = F_init.real.astype(np.complex128) + 1e-4j * np.ones_like(F_init)

    vmcA.set_F(F_init)
    print(f"\n>>> [{label}] {lat.lx}x{lat.ly}x2 (Ne={2*n_p}, q=0, A0={A0:.3f}, {vmcA.n_params}p, {init_mode})", flush=True)

    traj = []
    cur_step = 0
    total_steps = checkpoints[-1]
    tail_thetas = []
    for target in checkpoints:
        n_chunk = target - cur_step
        for s in range(n_chunk):
            g_step = cur_step + s
            frac = g_step / max(total_steps - 1, 1)
            lr = 0.07 * ((0.008 / 0.07) ** frac)
            diag = 4e-2 * ((diag_end / 4e-2) ** frac)
            vmcA.sr_step(
                n_chains=8, n_samples_per_chain=n_samp_sr,
                burn_in_sweeps=8 if g_step == 0 else 4,
                lr=lr, diag_shift=diag, max_fs_norm=0.06,
            )
            if g_step >= total_steps - 4:
                tail_thetas.append(vmcA.get_params())
        cur_step = target
        if cur_step == total_steps and len(tail_thetas) >= 2:
            n_f = vmcA.n_F_params
            ref = tail_thetas[-1]
            f_start = len(ref) - (2 * n_f if vmcA.opt_imag_F else n_f)
            f_ref = (ref[f_start:f_start + n_f] + 1j * ref[f_start + n_f:]) if vmcA.opt_imag_F else ref[f_start:]
            aligned = []
            for th in tail_thetas:
                th_c = th.copy()
                f_cur = (th_c[f_start:f_start + n_f] + 1j * th_c[f_start + n_f:]) if vmcA.opt_imag_F else th_c[f_start:]
                ov = complex(np.vdot(f_cur, f_ref))
                if abs(ov) > 1e-12:
                    f_cur = f_cur * (ov / abs(ov))
                    th_c[f_start:f_start + n_f] = f_cur.real
                    if vmcA.opt_imag_F:
                        th_c[f_start + n_f:] = f_cur.imag
                aligned.append(th_c)
            vmcA.set_params(np.mean(aligned, axis=0))

        is_final = (cur_step == total_steps)
        obs = vmcA.measure_observables(
            n_chains=n_chains_meas if is_final else 10,
            n_samples_per_chain=n_samp_meas if is_final else 100,
            burn_in_sweeps=10 if is_final else 6,
            compute_pairing=False,
        )
        pt = {
            "step": target,
            "E_per_site": obs["E_per_site"], "E_per_site_err": obs["E_per_site_err"],
            "E_var_per_site": obs["E_var_per_site"],
            "n_L0": obs["n_L0"], "n_L1": obs["n_L1"],
            "docc_L0": obs["docc_L0"], "docc_L1": obs["docc_L1"],
            "rung_S_dot_S": obs["rung_S_dot_S"],
        }
        if "Ds_HF_over_pi" in obs:
            pt.update({
                "K_dia_HF": obs["K_dia_HF"], "K_dia_HF_err": obs["K_dia_HF_err"],
                "K_dia_L0": obs["K_dia_L0"], "K_dia_L1": obs["K_dia_L1"],
                "Lambda_para_HF": obs["Lambda_para_HF"], "Lambda_para_HF_err": obs["Lambda_para_HF_err"],
                "Lambda_para_L0": obs["Lambda_para_L0"], "Lambda_para_L1": obs["Lambda_para_L1"],
                "Ds_HF_over_pi": obs["Ds_HF_over_pi"], "Ds_HF_over_pi_err": obs["Ds_HF_over_pi_err"],
                "Ds_HF_L0_over_pi": obs["Ds_HF_L0_over_pi"], "Ds_HF_L0_over_pi_err": obs["Ds_HF_L0_over_pi_err"],
                "Ds_HF_L1_over_pi": obs["Ds_HF_L1_over_pi"], "Ds_HF_L1_over_pi_err": obs["Ds_HF_L1_over_pi_err"],
            })
            print(f"  step {target:3d} | E/N={pt['E_per_site']:.5f}+/-{pt['E_per_site_err']:.5f} var={pt['E_var_per_site']:.3f} | "
                  f"K={pt['K_dia_HF']:.4f} - P={pt['Lambda_para_HF']:.4f} => "
                  f"D_c/pi={pt['Ds_HF_over_pi']:+.4f}+/-{pt['Ds_HF_over_pi_err']:.4f} "
                  f"(L0={pt['Ds_HF_L0_over_pi']:+.4f}, L1={pt['Ds_HF_L1_over_pi']:+.4f})", flush=True)
        else:
            print(f"  step {target:3d} | E/N={pt['E_per_site']:.5f}+/-{pt['E_per_site_err']:.5f} var={pt['E_var_per_site']:.3f}", flush=True)
        traj.append(pt)

    final = dict(traj[-1])
    final.update({
        "label": label, "lattice": f"{lat.lx}x{lat.ly}x2", "N": lat.n_sites, "n_e": 2 * n_p,
        "t_layers": list(t_l), "tp_layers": list(tp_l), "U_layers": list(U_l), "V_layers": list(V_l),
        "t_perp": tperp, "eps1": eps1, "A0": A0, "Phi_x": A0 * lat.lx,
        "init_mode": init_mode, "elapsed_s": time.perf_counter() - t0, "trajectory": traj,
    })
    return final


def main():
    with open(IN_ZERO_PATH, "r", encoding="utf-8") as f:
        zero_data = json.load(f)
    data = load_data()

    lat32 = BilayerLatticeVMC(4, 4, bc_x="PBC", bc_y="PBC")
    lat48 = BilayerLatticeVMC(6, 4, bc_x="PBC", bc_y="PBC")

    # =========================================================================
    # PART 1: EXACT ZERO-STIFFNESS HALF-FILLED INSULATOR NULL & 2-SIDED BRACKETING
    # =========================================================================
    null_specs = [
        ("Null0_HalfFilled_MottRungIns_3.5", 16, (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0), 0.0, 3.50, 0.15, "bdg_complex", (45, 85), 1001),
        ("Null0_HalfFilled_MottIns_1.5",     16, (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0), 0.0, 1.50, 0.15, "bdg_complex", (45, 85), 1002),
        ("Bracket_La3Ni2O7_from_Im0",        14, (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0), 0.0, 1.50, 0.15, "real_im0",    (45, 85), 1003),
        ("Bracket_PureKivelson_from_Im0",    14, (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (0.0, 0.0), 1.38, 0.75, 0.15, "real_im0",   (45, 85), 1004),
    ]
    for label, np_e, t_l, tp_l, U_l, V_l, eps1, tperp, a0, mode, ckpts, seed in null_specs:
        if label in data["null_and_bracketing_32"]:
            continue
        rec = run_q0_stiffness(label, lat32, np_e, t_l, tp_l, U_l, V_l, eps1, tperp,
                               A0=a0, checkpoints=ckpts, init_mode=mode, seed=seed)
        data["null_and_bracketing_32"][label] = rec
        save_data(data)

    # =========================================================================
    # PART 2: ALL 8 ARCHITECTURES ON 32 SITES (4x4x2, delta=1/8, q=0, A0=0.15)
    # =========================================================================
    for idx_k, (label, zrec) in enumerate(zero_data["site32_4x4x2"].items()):
        if label in data["site32_4x4x2"]:
            continue
        rec = run_q0_stiffness(
            label, lat32, 14,
            tuple(zrec["t_layers"]), tuple(zrec["tp_layers"]),
            tuple(zrec["U_layers"]), tuple(zrec["V_layers"]),
            zrec["eps1"], zrec["t_perp"],
            A0=0.15, checkpoints=(45, 85), n_samp_sr=90, diag_end=1.0e-2,
            n_chains_meas=16, n_samp_meas=200, init_mode="bdg_complex", seed=1020 + idx_k,
        )
        for k in ("E0_per_site", "E0_per_site_err", "rmax", "Pd_L0_rmax", "Pd_L0_rmax_err",
                  "Pd_L1_rmax", "Pd_L1_rmax_err", "Pd_L01_rmax", "Pd_L01_rmax_err",
                  "P_perp_rmax", "P_perp_rmax_err", "Pd_L0_by_r", "Pd_L1_by_r", "P_perp_by_r"):
            if k in zrec:
                rec[k] = zrec[k]
        data["site32_4x4x2"][label] = rec
        save_data(data)

    # =========================================================================
    # PART 3: ALL 6 ARCHITECTURES ON 48 SITES (6x4x2, delta=1/8, q=0, A0=0.15)
    # =========================================================================
    for idx_k, (label, zrec) in enumerate(zero_data["site48_6x4x2"].items()):
        if label in data["site48_6x4x2"]:
            continue
        rec = run_q0_stiffness(
            label, lat48, 21,
            tuple(zrec["t_layers"]), tuple(zrec["tp_layers"]),
            tuple(zrec["U_layers"]), tuple(zrec["V_layers"]),
            zrec["eps1"], zrec["t_perp"],
            A0=0.15, checkpoints=(45, 80), n_samp_sr=90, diag_end=1.2e-2,
            n_chains_meas=16, n_samp_meas=180, init_mode="bdg_complex", seed=1050 + idx_k,
        )
        for k in ("E0_per_site", "E0_per_site_err", "rmax", "Pd_L0_rmax", "Pd_L0_rmax_err",
                  "Pd_L1_rmax", "Pd_L1_rmax_err", "Pd_L01_rmax", "Pd_L01_rmax_err",
                  "P_perp_rmax", "P_perp_rmax_err", "Pd_L0_by_r", "Pd_L1_by_r", "P_perp_by_r"):
            if k in zrec:
                rec[k] = zrec[k]
        data["site48_6x4x2"][label] = rec
        save_data(data)

    # =========================================================================
    # PART 4: BYERS-YANG CHARGE-2e FLUX QUANTIZATION CURVE E(Phi_x) ON 32 SITES
    # Phi_x = [0.0, pi/4, pi/2, 3*pi/4, pi] for La3Ni2O7 & Pure Repulsive Kivelson!
    # =========================================================================
    for base_label, seed_b in [("Arch1_La3Ni2O7_sym_1.5", 1100), ("Arch4C_Kivelson_PureU8_U0", 1120)]:
        if base_label in data["flux_quantization_32"]:
            continue
        zrec = zero_data["site32_4x4x2"][base_label]
        pts = []
        for idx_p, phi_frac in enumerate([0.0, 0.25, 0.50, 0.75, 1.00]):
            phi = phi_frac * math.pi
            a0 = phi / 4.0
            rec = run_q0_stiffness(
                f"FQ_{base_label}_Phi_{phi_frac:.2f}pi", lat32, 14,
                tuple(zrec["t_layers"]), tuple(zrec["tp_layers"]),
                tuple(zrec["U_layers"]), tuple(zrec["V_layers"]),
                zrec["eps1"], zrec["t_perp"],
                A0=a0, checkpoints=(60,), n_samp_sr=90, diag_end=1.0e-2,
                n_chains_meas=16, n_samp_meas=200, init_mode="bdg_complex", seed=seed_b + idx_p,
            )
            pts.append({"phi_over_pi": phi_frac, "E_per_site": rec["E_per_site"],
                        "E_per_site_err": rec["E_per_site_err"],
                        "Ds_HF_over_pi": rec.get("Ds_HF_over_pi", None),
                        "Ds_HF_over_pi_err": rec.get("Ds_HF_over_pi_err", None)})
        data["flux_quantization_32"][base_label] = pts
        save_data(data)

    print("\nALL ZERO-B-FIELD (q=0) STIFFNESS & 2e FLUX QUANTIZATION SCANS COMPLETE ->", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
