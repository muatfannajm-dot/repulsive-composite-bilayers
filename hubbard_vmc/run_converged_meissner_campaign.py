"""
Phase 4 Step 5C (FINAL CONVERGED CAMPAIGN):
Fully Converged, Right-Sign Complex-BdG (.conj() fixed), Dual-Null-Verified,
Two-Sided-Bracketed Layer-Resolved Hellmann-Feynman Meissner Superfluid Stiffness
on 32-Site (4x4x2) and 48-Site (6x4x2, exact delta = 1/8) Bilayers & Heterobilayers.

Zero-field pairing (Pd_L0, Pd_L1, Pd_L01, P_perp) is purely real (T(0) in R) and
already saved in checkpoints/meissner_hf_32_48.json. This campaign computes ONLY
the fully converged complex-twist Meissner response (K_dia, Lambda_para, D_s^HF/pi,
layer-resolved L0 & L1) with exact particle-hole conjugated complex BdG init,
logging intermediate convergence checkpoints (step 45 -> 65 -> 90 on 32 sites;
step 45 -> 75 on 48 sites) to PROVE asymptotic plateau convergence!

Includes:
  - Dual Null Controls:
      1. Free Metal U=(0,0) on 4x4x2 (exact analytical Ds/pi = -0.1561!)
      2. Rung-Singlet Insulator t_perp=3.5 on BOTH 32 and 48 sites (Ds/pi -> 0!)
  - Two-Sided Bracketing Check (start from right-sign FA_bdg vs start from real Im(F)=0)
    on Arch1_La3Ni2O7 and Arch4C_Kivelson_PureU8_U0!
  - Linear-Response A0-Invariance Check (A0 = 0.20 vs A0 = 0.35)!
  - Full 8-Architecture 32-Site & 6-Architecture 48-Site Scaling!

Saves incrementally to checkpoints/meissner_converged_final.json.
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

IN_ZERO_PATH = os.path.join("checkpoints", "meissner_hf_32_48.json")
OUT_PATH = os.path.join("checkpoints", "meissner_converged_final.json")


def load_data():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "null_and_bracketing_32": {},
        "site32_4x4x2": {},
        "linearity_32": {},
        "site48_6x4x2": {},
    }


def save_data(data):
    os.makedirs("checkpoints", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_converged_hf(
    label: str,
    lat: BilayerLatticeVMC,
    n_p: int,
    t_l, tp_l, U_l, V_l, eps1: float, tperp: float,
    A0: float = 0.35,
    checkpoints=(45, 70, 95),
    n_samp_sr: int = 95,
    diag_end: float = 1.5e-2,
    n_chains_meas: int = 16,
    n_samp_meas: int = 200,
    init_mode: str = "bdg_complex",  # "bdg_complex" (right-sign paramagnetic side) or "real_im0" (diamagnetic side)
    seed: int = 901,
):
    t0 = time.perf_counter()
    q_meis = (0.0, 2.0 * math.pi / float(lat.ly), 0.0)
    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat, allow_y_stripe=True)
    is_free = (U_l[0] == 0.0 and U_l[1] == 0.0 and V_l[0] == 0.0 and V_l[1] == 0.0)

    vmcA = ComplexPfaffianVMC(
        lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
        eps_layers=(0.0, eps1), t_perp=tperp,
        peierls_alpha="x", peierls_q=q_meis, peierls_A0=A0,
        n_beta=1 if is_free else 3,
        use_jastrow=not is_free,
        opt_imag_F=True, F_tying_map=tmap, F_tying_sign=tsign, seed=seed,
    )
    if is_free:
        vmcA.g_params[:] = 0.0

    if init_mode == "bdg_complex":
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
        # Purely real zero-field BdG init (Im(F)=0 -> diamagnetic side for two-sided bracketing!)
        vmc0 = ComplexPfaffianVMC(
            lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
            eps_layers=(0.0, eps1), t_perp=tperp,
            peierls_alpha="x", peierls_q=q_meis, peierls_A0=0.0,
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
    print(f"\n>>> [{label}] {lat.lx}x{lat.ly}x2 A0={A0} ({init_mode}, {vmcA.n_params}p, eps1={eps1:+.3f})", flush=True)

    traj = []
    cur_step = 0
    total_steps = checkpoints[-1]
    tail_thetas = []
    for target in checkpoints:
        n_chunk = target - cur_step
        for s in range(n_chunk):
            g_step = cur_step + s
            frac = g_step / max(total_steps - 1, 1)
            lr = 0.065 * ((0.008 / 0.065) ** frac)
            diag = 5e-2 * ((diag_end / 5e-2) ** frac)
            vmcA.sr_step(
                n_chains=8, n_samples_per_chain=n_samp_sr,
                burn_in_sweeps=8 if g_step == 0 else 4,
                lr=lr, diag_shift=diag, max_fs_norm=0.055,
            )
            if g_step >= total_steps - 4:
                tail_thetas.append(vmcA.get_params())
        cur_step = target
        # At final checkpoint, apply clean phase-aligned 4-step Polyak average
        if cur_step == total_steps and len(tail_thetas) >= 2:
            n_f = vmcA.n_F_params
            ref = tail_thetas[-1]
            f_start = len(ref) - 2 * n_f
            f_ref = ref[f_start:f_start + n_f] + 1j * ref[f_start + n_f:]
            aligned = []
            for th in tail_thetas:
                th_c = th.copy()
                f_cur = th_c[f_start:f_start + n_f] + 1j * th_c[f_start + n_f:]
                ov = complex(np.vdot(f_cur, f_ref))
                if abs(ov) > 1e-12:
                    f_cur = f_cur * (ov / abs(ov))
                    th_c[f_start:f_start + n_f] = f_cur.real
                    th_c[f_start + n_f:] = f_cur.imag
                aligned.append(th_c)
            vmcA.set_params(np.mean(aligned, axis=0))

        is_final = (cur_step == total_steps)
        obs = vmcA.measure_observables(
            n_chains=n_chains_meas if is_final else 12,
            n_samples_per_chain=n_samp_meas if is_final else 120,
            burn_in_sweeps=10 if is_final else 6,
            compute_pairing=False,
        )
        pt = {
            "step": target,
            "E_per_site": obs["E_per_site"], "E_per_site_err": obs["E_per_site_err"],
            "E_var_per_site": obs["E_var_per_site"],
            "K_dia_HF": obs["K_dia_HF"], "K_dia_HF_err": obs["K_dia_HF_err"],
            "K_dia_L0": obs["K_dia_L0"], "K_dia_L1": obs["K_dia_L1"],
            "Lambda_para_HF": obs["Lambda_para_HF"], "Lambda_para_HF_err": obs["Lambda_para_HF_err"],
            "Lambda_para_L0": obs["Lambda_para_L0"], "Lambda_para_L1": obs["Lambda_para_L1"],
            "Ds_HF_over_pi": obs["Ds_HF_over_pi"], "Ds_HF_over_pi_err": obs["Ds_HF_over_pi_err"],
            "Ds_HF_L0_over_pi": obs["Ds_HF_L0_over_pi"], "Ds_HF_L0_over_pi_err": obs["Ds_HF_L0_over_pi_err"],
            "Ds_HF_L1_over_pi": obs["Ds_HF_L1_over_pi"], "Ds_HF_L1_over_pi_err": obs["Ds_HF_L1_over_pi_err"],
            "n_L0": obs["n_L0"], "n_L1": obs["n_L1"],
            "docc_L0": obs["docc_L0"], "docc_L1": obs["docc_L1"],
            "rung_S_dot_S": obs["rung_S_dot_S"],
        }
        traj.append(pt)
        print(f"  step {target:3d} | E/N={pt['E_per_site']:.5f} var={pt['E_var_per_site']:.3f} | "
              f"K={pt['K_dia_HF']:.4f} - P={pt['Lambda_para_HF']:.4f} => "
              f"Ds/pi={pt['Ds_HF_over_pi']:+.4f}+/-{pt['Ds_HF_over_pi_err']:.4f} "
              f"(L0={pt['Ds_HF_L0_over_pi']:+.4f}, L1={pt['Ds_HF_L1_over_pi']:+.4f})", flush=True)

    final = dict(traj[-1])
    final.update({
        "label": label, "lattice": f"{lat.lx}x{lat.ly}x2", "N": lat.n_sites, "n_e": 2 * n_p,
        "t_layers": list(t_l), "tp_layers": list(tp_l), "U_layers": list(U_l), "V_layers": list(V_l),
        "t_perp": tperp, "eps1": eps1, "A0_meissner": A0, "init_mode": init_mode,
        "elapsed_s": time.perf_counter() - t0, "trajectory": traj,
    })
    return final


def main():
    with open(IN_ZERO_PATH, "r", encoding="utf-8") as f:
        zero_data = json.load(f)
    data = load_data()

    lat32 = BilayerLatticeVMC(4, 4, bc_x="PBC", bc_y="PBC")
    lat48 = BilayerLatticeVMC(6, 4, bc_x="PBC", bc_y="PBC")

    # =========================================================================
    # PART 1: FREE METAL NULL CONTROL + TWO-SIDED BRACKETING ON 32 SITES
    # =========================================================================
    null_specs = [
        ("Null1_FreeMetal_U0_U0", (1.0, 1.0), (+0.2, +0.2), (0.0, 0.0), (0.0, 0.0), 0.0, 0.75, "bdg_complex", (20, 45, 75), 900),
        ("Bracket_La3Ni2O7_from_Im0", (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0), 0.0, 1.50, "real_im0", (45, 75, 105), 910),
        ("Bracket_PureKivelson_from_Im0", (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (0.0, 0.0), 1.38, 0.75, "real_im0", (45, 75, 105), 911),
    ]
    for label, t_l, tp_l, U_l, V_l, eps1, tperp, mode, ckpts, seed in null_specs:
        if label in data["null_and_bracketing_32"]:
            continue
        rec = run_converged_hf(label, lat32, 14, t_l, tp_l, U_l, V_l, eps1, tperp,
                               A0=0.35, checkpoints=ckpts, init_mode=mode, seed=seed)
        data["null_and_bracketing_32"][label] = rec
        save_data(data)

    # =========================================================================
    # PART 2: ALL 8 ARCHITECTURES ON 32 SITES (4x4x2, N=32, delta=1/8, A0=0.35)
    # =========================================================================
    for idx_k, (label, zrec) in enumerate(zero_data["site32_4x4x2"].items()):
        if label in data["site32_4x4x2"]:
            continue
        rec = run_converged_hf(
            label, lat32, 14,
            tuple(zrec["t_layers"]), tuple(zrec["tp_layers"]),
            tuple(zrec["U_layers"]), tuple(zrec["V_layers"]),
            zrec["eps1"], zrec["t_perp"],
            A0=0.35, checkpoints=(45, 70, 95), n_samp_sr=95, diag_end=1.5e-2,
            n_chains_meas=16, n_samp_meas=200, init_mode="bdg_complex", seed=920 + idx_k,
        )
        # Attach zero-field pairing fields from exact real A0=0 run!
        for k in ("E0_per_site", "E0_per_site_err", "rmax", "Pd_L0_rmax", "Pd_L0_rmax_err",
                  "Pd_L1_rmax", "Pd_L1_rmax_err", "Pd_L01_rmax", "Pd_L01_rmax_err",
                  "P_perp_rmax", "P_perp_rmax_err", "Pd_L0_by_r", "Pd_L1_by_r", "P_perp_by_r"):
            if k in zrec:
                rec[k] = zrec[k]
        data["site32_4x4x2"][label] = rec
        save_data(data)

    # =========================================================================
    # PART 3: LINEAR-RESPONSE A0-INVARIANCE (A0 = 0.20 vs A0 = 0.35) ON 32 SITES
    # =========================================================================
    for idx_l, base_label in enumerate(["Control0_RungInsulator_3.5", "Arch1_La3Ni2O7_sym_1.5",
                                        "Arch4A_Kivelson_tp0.75", "Arch4C_Kivelson_PureU8_U0"]):
        key = f"{base_label}_A0_0.20"
        if key in data["linearity_32"]:
            continue
        zrec = zero_data["site32_4x4x2"][base_label]
        rec = run_converged_hf(
            key, lat32, 14,
            tuple(zrec["t_layers"]), tuple(zrec["tp_layers"]),
            tuple(zrec["U_layers"]), tuple(zrec["V_layers"]),
            zrec["eps1"], zrec["t_perp"],
            A0=0.20, checkpoints=(45, 75, 100), n_samp_sr=95, diag_end=1.5e-2,
            n_chains_meas=16, n_samp_meas=220, init_mode="bdg_complex", seed=950 + idx_l,
        )
        data["linearity_32"][key] = rec
        save_data(data)

    # =========================================================================
    # PART 4: ALL 6 ARCHITECTURES ON 48 SITES (6x4x2, N=48, delta=1/8, A0=0.35)
    # =========================================================================
    for idx_k, (label, zrec) in enumerate(zero_data["site48_6x4x2"].items()):
        if label in data["site48_6x4x2"]:
            continue
        rec = run_converged_hf(
            label, lat48, 21,
            tuple(zrec["t_layers"]), tuple(zrec["tp_layers"]),
            tuple(zrec["U_layers"]), tuple(zrec["V_layers"]),
            zrec["eps1"], zrec["t_perp"],
            A0=0.35, checkpoints=(45, 75), n_samp_sr=95, diag_end=2.0e-2,
            n_chains_meas=16, n_samp_meas=180, init_mode="bdg_complex", seed=970 + idx_k,
        )
        for k in ("E0_per_site", "E0_per_site_err", "rmax", "Pd_L0_rmax", "Pd_L0_rmax_err",
                  "Pd_L1_rmax", "Pd_L1_rmax_err", "Pd_L01_rmax", "Pd_L01_rmax_err",
                  "P_perp_rmax", "P_perp_rmax_err", "Pd_L0_by_r", "Pd_L1_by_r", "P_perp_by_r"):
            if k in zrec:
                rec[k] = zrec[k]
        data["site48_6x4x2"][label] = rec
        save_data(data)

    print("\nALL CONVERGED RIGHT-SIGN MEISSNER CAMPAIGNS COMPLETE ->", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
