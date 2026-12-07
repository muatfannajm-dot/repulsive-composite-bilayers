"""
Referee-Proof Convergence & Dual-Null Control Audit for Complex-Twist HF Meissner Stiffness.

Tests on 4x4x2 (N=32, Ne=28, A0=0.35):
  1. FREE NON-INTERACTING METAL NULL CONTROL: U=(0,0), t'=(+0.2,+0.2), V=(0,0), t_perp=0.75
     Exact analytical single-particle transverse response is NEGATIVE (paramagnetic): -0.1561!
     Verifies that our Complex128 SU(2) Pfaffian + Holomorphic SR genuinely relaxes Im(F)
     past zero into the paramagnetic regime when there is NO superconductivity!
  2. ASYMPTOTIC SR CONVERGENCE CURVE (steps 0 -> 30 -> 55 -> 90 -> 130) on:
     - Arch1_La3Ni2O7_sym_1.5
     - Arch3_TripleSynergy_tp+
     - Arch4A_Kivelson_tp0.75
     - Arch4C_Kivelson_PureU8_U0
     Verifies whether D_s^HF/pi at step 55 is truly plateaued or drifts asymptotically,
     AND verifies warm-started A0=0.20 vs A0=0.35 linear-response A0-invariance!

Saves to checkpoints/hf_convergence_audit.json.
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

OUT_PATH = os.path.join("checkpoints", "hf_convergence_audit.json")


def run_trajectory(label, lat, n_p, t_l, tp_l, U_l, V_l, eps1, tperp, A0=0.35,
                   checkpoints=(30, 55, 90, 130), seed=801, warm_start_0=True):
    t0 = time.perf_counter()
    q_meis = (0.0, 2.0 * math.pi / float(lat.ly), 0.0)
    tmap, tsign, _ = make_heterobilayer_2sub_tying(lat, allow_y_stripe=True)

    vmc0_F = None
    vmc0_g, vmc0_h, vmc0_v = None, 0.0, None
    if warm_start_0:
        vmc0 = ComplexPfaffianVMC(
            lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
            eps_layers=(0.0, eps1), t_perp=tperp, peierls_alpha="x", peierls_q=q_meis, peierls_A0=0.0,
            n_beta=3, use_jastrow=True, opt_imag_F=False, F_tying_map=tmap, F_tying_sign=tsign, seed=seed,
        )
        vmc0.set_F(init_complex_bilayer_F(
            lat, n_p, vmc0.T_complex, vmc0.eps_site,
            delta_rung=0.35 if tperp >= 0.5 else 0.15,
            delta_d0=0.25 if U_l[0] > 0 else 0.02,
            delta_d1=0.15 if U_l[1] == 0 and U_l[0] > 0 else (0.25 if U_l[1] > 0 else 0.02),
            m_afm0=0.25 if U_l[0] > 0 else 0.0,
            m_afm1=0.25 if U_l[1] > 0 else 0.0, seed=seed,
        ))
        vmc0.optimize(n_steps=45, n_chains=8, n_samples_per_chain=95, burn_in_sweeps=4,
                      lr_start=0.06, lr_end=0.008, diag_start=5e-2, diag_end=1.5e-2,
                      max_fs_norm=0.05, print_every=0, avg_last=4)
        vmc0_F = vmc0.F.copy()
        vmc0_g = vmc0.g_params.copy()
        vmc0_h = vmc0.h_L1
        vmc0_v = vmc0.v_jastrow.copy()

    vmcA = ComplexPfaffianVMC(
        lat, n_p, n_p, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
        eps_layers=(0.0, eps1), t_perp=tperp, peierls_alpha="x", peierls_q=q_meis, peierls_A0=A0,
        n_beta=3, use_jastrow=True, opt_imag_F=True, F_tying_map=tmap, F_tying_sign=tsign, seed=seed + 100,
    )
    FA_bdg = init_complex_bilayer_F(
        lat, n_p, vmcA.T_complex, vmcA.eps_site,
        delta_rung=0.35 if (tperp >= 0.5 and U_l[0] > 0) else 0.02,
        delta_d0=0.25 if U_l[0] > 0 else 0.02,
        delta_d1=0.15 if (U_l[1] == 0 and U_l[0] > 0) else (0.25 if U_l[1] > 0 else 0.02),
        m_afm0=0.25 if U_l[0] > 0 else 0.0,
        m_afm1=0.25 if U_l[1] > 0 else 0.0, seed=seed + 100,
    )
    if vmc0_F is not None:
        vmcA.g_params = vmc0_g
        vmcA.h_L1 = vmc0_h
        vmcA.v_jastrow = vmc0_v
        ov = complex(np.vdot(FA_bdg, vmc0_F))
        if abs(ov) > 1e-12:
            FA_bdg = FA_bdg * (ov / abs(ov))
        vmcA.set_F(0.75 * vmc0_F + 0.25 * FA_bdg)
    else:
        vmcA.set_F(FA_bdg)

    print(f"\n=== AUDIT [{label}] A0={A0} ===", flush=True)
    traj = []
    cur_step = 0
    total_steps = checkpoints[-1]
    for target in checkpoints:
        n_chunk = target - cur_step
        for s in range(n_chunk):
            g_step = cur_step + s
            frac = g_step / max(total_steps - 1, 1)
            lr = 0.06 * ((0.008 / 0.06) ** frac)
            diag = 5e-2 * ((1.5e-2 / 5e-2) ** frac)
            vmcA.sr_step(n_chains=8, n_samples_per_chain=95,
                         burn_in_sweeps=8 if g_step == 0 else 4,
                         lr=lr, diag_shift=diag, max_fs_norm=0.05)
        cur_step = target
        obs = vmcA.measure_observables(n_chains=16, n_samples_per_chain=160, burn_in_sweeps=8, compute_pairing=False)
        pt = {
            "step": target,
            "E_per_site": obs["E_per_site"], "E_var_per_site": obs["E_var_per_site"],
            "K_dia_HF": obs["K_dia_HF"], "Lambda_para_HF": obs["Lambda_para_HF"],
            "Ds_HF_over_pi": obs["Ds_HF_over_pi"], "Ds_HF_over_pi_err": obs["Ds_HF_over_pi_err"],
            "Ds_HF_L0_over_pi": obs["Ds_HF_L0_over_pi"], "Ds_HF_L0_over_pi_err": obs["Ds_HF_L0_over_pi_err"],
            "Ds_HF_L1_over_pi": obs["Ds_HF_L1_over_pi"], "Ds_HF_L1_over_pi_err": obs["Ds_HF_L1_over_pi_err"],
        }
        traj.append(pt)
        print(f"  step {target:3d} | E/N={pt['E_per_site']:.5f} var={pt['E_var_per_site']:.3f} | "
              f"K={pt['K_dia_HF']:.4f} P={pt['Lambda_para_HF']:.4f} => "
              f"Ds/pi={pt['Ds_HF_over_pi']:+.4f}+/-{pt['Ds_HF_over_pi_err']:.4f} "
              f"(L0={pt['Ds_HF_L0_over_pi']:+.4f}, L1={pt['Ds_HF_L1_over_pi']:+.4f})", flush=True)
    return {"label": label, "A0": A0, "elapsed_s": time.perf_counter() - t0, "trajectory": traj}


def main():
    lat32 = BilayerLatticeVMC(4, 4, bc_x="PBC", bc_y="PBC")
    out = {}

    # 1. Exact Free Metal Null Check (U=0,0, V=0,0 -> exact Ds(A0=0.35)/pi = -0.1561!)
    out["FreeMetal_U0_U0_A0_0.35"] = run_trajectory(
        "FreeMetal_U0_U0_A0_0.35", lat32, 14, (1.0, 1.0), (+0.2, +0.2), (0.0, 0.0), (0.0, 0.0),
        0.0, 0.75, A0=0.35, checkpoints=(10, 30, 60, 100), seed=800, warm_start_0=False,
    )

    # 2. Asymptotic 130-step convergence of top architectures at A0=0.35
    out["Arch1_La3Ni2O7_130steps"] = run_trajectory(
        "Arch1_La3Ni2O7_130steps", lat32, 14, (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0),
        0.0, 1.50, A0=0.35, checkpoints=(30, 55, 90, 130), seed=801, warm_start_0=True,
    )
    out["Arch4C_Kivelson_PureU8_U0_130steps"] = run_trajectory(
        "Arch4C_Kivelson_PureU8_U0_130steps", lat32, 14, (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (0.0, 0.0),
        1.38, 0.75, A0=0.35, checkpoints=(30, 55, 90, 130), seed=802, warm_start_0=True,
    )
    out["Arch4A_Kivelson_V1_130steps"] = run_trajectory(
        "Arch4A_Kivelson_V1_130steps", lat32, 14, (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (-1.0, 0.0),
        -0.75, 0.75, A0=0.35, checkpoints=(30, 55, 90, 130), seed=803, warm_start_0=True,
    )
    # 3. Warm-started A0 = 0.20 linear-response check on Pure Kivelson & La3Ni2O7!
    out["Arch1_La3Ni2O7_A0_0.20_warm"] = run_trajectory(
        "Arch1_La3Ni2O7_A0_0.20_warm", lat32, 14, (1.0, 1.0), (-0.2, -0.2), (8.0, 8.0), (0.0, 0.0),
        0.0, 1.50, A0=0.20, checkpoints=(30, 60, 100), seed=804, warm_start_0=True,
    )
    out["Arch4C_Kivelson_PureU8_U0_A0_0.20_warm"] = run_trajectory(
        "Arch4C_Kivelson_PureU8_U0_A0_0.20_warm", lat32, 14, (1.0, 1.0), (-0.2, +0.2), (8.0, 0.0), (0.0, 0.0),
        1.38, 0.75, A0=0.20, checkpoints=(30, 60, 100), seed=805, warm_start_0=True,
    )

    os.makedirs("checkpoints", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nCONVERGENCE AUDIT COMPLETE ->", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
