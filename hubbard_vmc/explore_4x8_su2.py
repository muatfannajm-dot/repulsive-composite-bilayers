"""
Phase 2 Flagship Experiment: Exact SU(2) Spin-Singlet (S=0) + K=(0,0) Pfaffian mVMC
+ Exact 1-Step Variational Lanczos on the 4x8 PBC Torus (U/t = 8, delta = 1/8, Ne = 14+14).

Compares competing phases on 100% equal exact S=0 singlet footing (crash-resilient):
  - H7A: p4_stripe_pi (in-phase SC + pi-AFM) (129p, N_beta=4 x 4x-trans x Rx = G=32, warm-start from H5A)
  - H7B: general_stripe_200                  (221p, N_beta=4 x 8x-trans      = G=32, warm-start from H5B)
  - H7C: p4_stripe_pdw (anti-phase PDW)      (221p, N_beta=4 x 8x-trans      = G=32, inside y_stripe_afm_ry!)
  - H7D: uniform_dwave_2sub                  ( 53p, N_beta=4 x 2-sub trans   = G=8,  warm-start from uniform_2sub)
  - H8:  Exact 1-Step Variational Lanczos + Sorella-Imada zero-variance extrapolation on best SU(2) states.
"""

import json
import os
import numpy as np

from lattice import Lattice
from meanfield import build_bdg_pairing_matrix
from sublattice import (
    make_uniform_2sub_tying,
    make_p4_stripe_tying,
    make_y_stripe_afm_ry_tying,
)
from pfaffian_vmc import PfaffianHubbardVMC


def build_x_trans_perms(lat: Lattice, n_shifts: int, include_rx: bool = False):
    perms = []
    for dx in range(n_shifts):
        p = np.empty(lat.n_sites, dtype=np.int64)
        for i in range(lat.n_sites):
            x, y = int(lat.coords[i, 0]), int(lat.coords[i, 1])
            p[i] = lat.site((x + dx) % lat.lx, y)
        perms.append((p, 1.0))
        if include_rx:
            pr = np.empty(lat.n_sites, dtype=np.int64)
            for i in range(lat.n_sites):
                x, y = int(lat.coords[i, 0]), int(lat.coords[i, 1])
                pr[i] = lat.site((lat.lx - 1 - x + dx) % lat.lx, y)
            perms.append((pr, 1.0))
    return perms


def summarize_obs(label: str, obs: dict):
    sq = np.array(obs["S_q"])
    sq_e = np.array(obs["S_q_err"])
    nq = np.array(obs["N_q"])
    nq_e = np.array(obs["N_q_err"])
    pd = obs["P_d_by_r"]
    pde = obs["P_d_err_by_r"]
    pxy = obs["Phi_xy_by_r"]
    pxye = obs["Phi_xy_err_by_r"]
    print(
        f"  [{label}] E/N = {obs['E_per_site']:.6f} +/- {obs['E_per_site_err']:.6f} "
        f"| var/N = {obs['E_var_per_site']:.4f} | D/N = {obs['double_occ']:.5f} "
        f"| <S^2> = {obs['S_total_sq']:.5f} +/- {obs['S_total_sq_err']:.5f}",
        flush=True,
    )
    print(
        f"    S(pi,pi)={sq[4,2]:.4f}+/-{sq_e[4,2]:.4f}, S(3pi/4,pi)={sq[3,2]:.4f}+/-{sq_e[3,2]:.4f}, "
        f"N(pi/2,0)={nq[2,0]:.4f}+/-{nq_e[2,0]:.4f}",
        flush=True,
    )
    print(
        f"    Pd(0)={pd['0.0']:.5f}, Pd(2)={pd['2.0']:.5f}, "
        f"Pd(3)={pd['3.0']:.5f}+/-{pde['3.0']:.5f}, Pd(4)={pd['4.0']:.5f}+/-{pde['4.0']:.5f}, "
        f"Pd(4.47)={pd['4.472136']:.5f}+/-{pde['4.472136']:.5f}, Phi_xy(4.47)={pxy['4.472136']:.5f}+/-{pxye['4.472136']:.5f}",
        flush=True,
    )


def save_json(path: str, data: dict):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def run():
    lat = Lattice(8, 4, bc_x="PBC", bc_y="PBC")
    fmap_unif, _ = make_uniform_2sub_tying(lat)
    fmap_p4, _ = make_p4_stripe_tying(lat, pi_phase_shift=True)
    fmap_gen, _ = make_y_stripe_afm_ry_tying(lat)

    perms_x2 = build_x_trans_perms(lat, n_shifts=2, include_rx=False)
    perms_p4_rx = build_x_trans_perms(lat, n_shifts=4, include_rx=True)
    perms_x8 = build_x_trans_perms(lat, n_shifts=8, include_rx=False)

    out_path = "checkpoints/results_4x8_pbc_su2.json"
    if os.path.exists(out_path):
        with open(out_path) as f:
            all_results = json.load(f)
    else:
        all_results = {}

    for tag, tp in [("tp0", 0.0), ("tp-02", -0.2)]:
        print(f"\n{'#'*78}")
        print(f"4x8 PBC TORUS — EXACT SU(2) S=0 + K=(0,0) PFAFFIAN | t'/t = {tp}")
        print(f"{'#'*78}", flush=True)
        res_tp = all_results.get(tag, {"tp": tp, "lattice": "4x8_PBC", "n_up": 14, "n_dn": 14, "U": 8.0, "n_beta": 4})

        # ------------------------------------------------------------------
        # 1. H7A: In-Phase p4 Stripe + SU(2) S=0 + K=(0,0) x Rx (129p, G=32)
        # ------------------------------------------------------------------
        ckpt_h7a = f"checkpoints/pf_4x8_pbc_{tag}_H7A_p4_SU2.npz"
        vmc_h7a = PfaffianHubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0, n_beta=4,
            spatial_perms=perms_p4_rx, use_jastrow=True, use_spin_jastrow=False,
            use_dh=True, opt_F=True, F_tying_map=fmap_p4, seed=303
        )
        if "H7A_p4_stripe_SU2" not in res_tp or not os.path.exists(ckpt_h7a):
            print(f"\n--- [{tag}] H7A: p4_stripe_pi + SU(2) S=0 + K=(0,0) x Rx (129p, G=32) ---", flush=True)
            vmc_h7a.load_checkpoint(f"checkpoints/vmc_4x8_pbc_{tag}_H5A_p4_K0_G16.npz")
            vmc_h7a.optimize(
                n_steps=50, n_chains=16, n_samples_per_chain=120,
                lr_start=0.04, lr_end=0.012, diag_start=2e-2, diag_end=3e-3,
                max_fs_norm=0.045, print_every=15, avg_last=6
            )
            obs_h7a = vmc_h7a.measure_observables(n_chains=16, n_samples_per_chain=200, burn_in_sweeps=15)
            summarize_obs(f"{tag} H7A_p4_SU2", obs_h7a)
            vmc_h7a.save_checkpoint(ckpt_h7a)
            res_tp["H7A_p4_stripe_SU2"] = {"n_params": vmc_h7a.n_params, "G": vmc_h7a.n_sym, "obs": obs_h7a}
            all_results[tag] = res_tp
            save_json(out_path, all_results)
        else:
            vmc_h7a.load_checkpoint(ckpt_h7a)
            print(f"  [SKIP] Loaded existing {tag} H7A_p4_stripe_SU2", flush=True)

        # ------------------------------------------------------------------
        # 2. H7B: General Stripe (221p) + SU(2) S=0 + K=(0,0) (G=32)
        # ------------------------------------------------------------------
        ckpt_h7b = f"checkpoints/pf_4x8_pbc_{tag}_H7B_gen_SU2.npz"
        vmc_h7b = PfaffianHubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0, n_beta=4,
            spatial_perms=perms_x8, use_jastrow=True, use_spin_jastrow=False,
            use_dh=True, opt_F=True, F_tying_map=fmap_gen, seed=404
        )
        if "H7B_gen_stripe_SU2" not in res_tp or not os.path.exists(ckpt_h7b):
            print(f"\n--- [{tag}] H7B: general_stripe_200 + SU(2) S=0 + K=(0,0) (221p, G=32) ---", flush=True)
            vmc_h7b.load_checkpoint(f"checkpoints/vmc_4x8_pbc_{tag}_H5B_gen_K0_G16.npz")
            vmc_h7b.optimize(
                n_steps=50, n_chains=16, n_samples_per_chain=120,
                lr_start=0.04, lr_end=0.012, diag_start=2e-2, diag_end=3e-3,
                max_fs_norm=0.045, print_every=15, avg_last=6
            )
            obs_h7b = vmc_h7b.measure_observables(n_chains=16, n_samples_per_chain=200, burn_in_sweeps=15)
            summarize_obs(f"{tag} H7B_gen_SU2", obs_h7b)
            vmc_h7b.save_checkpoint(ckpt_h7b)
            res_tp["H7B_gen_stripe_SU2"] = {"n_params": vmc_h7b.n_params, "G": vmc_h7b.n_sym, "obs": obs_h7b}
            all_results[tag] = res_tp
            save_json(out_path, all_results)
        else:
            vmc_h7b.load_checkpoint(ckpt_h7b)
            print(f"  [SKIP] Loaded existing {tag} H7B_gen_stripe_SU2", flush=True)

        # ------------------------------------------------------------------
        # 3. H7C: Anti-Phase PDW + pi-AFM inside y_stripe_afm_ry (221p, G=32)
        #    (Preserves EVEN kinetic Fermi sea + ODD PDW pairing + ODD pi-AFM!)
        # ------------------------------------------------------------------
        ckpt_h7c = f"checkpoints/pf_4x8_pbc_{tag}_H7C_pdw_SU2.npz"
        vmc_pdw = PfaffianHubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0, n_beta=4,
            spatial_perms=perms_x8, use_jastrow=True, use_spin_jastrow=False,
            use_dh=True, opt_F=True, F_tying_map=fmap_gen, seed=202
        )
        if "H7C_p4_pdw_SU2" not in res_tp or not os.path.exists(ckpt_h7c):
            print(f"\n--- [{tag}] H7C: p4_stripe_pdw (anti-phase PDW) + SU(2) S=0 + K=(0,0) (221p, G=32) ---", flush=True)
            # Load converged Jastrow + DH from H7A as warm-start correlators, set fresh anti-phase PDW BdG F
            vmc_pdw.g_gutz = vmc_h7a.g_gutz
            vmc_pdw.v_jastrow = vmc_h7a.v_jastrow.copy()
            vmc_pdw.alpha_dh = vmc_h7a.alpha_dh.copy()
            F_pdw0 = build_bdg_pairing_matrix(
                lat, 14, 14, t=1.0, tp_eff=tp, delta_d=0.20,
                stripe_period=4, m_stripe=0.35, v_cdw=0.20, pdw_sign_flip=True, mu_shift=-0.25
            )
            vmc_pdw.set_F(F_pdw0)
            vmc_pdw.optimize(
                n_steps=60, n_chains=16, n_samples_per_chain=120,
                lr_start=0.07, lr_end=0.015, diag_start=2e-2, diag_end=3e-3,
                max_fs_norm=0.06, print_every=15, avg_last=6
            )
            obs_pdw = vmc_pdw.measure_observables(n_chains=16, n_samples_per_chain=200, burn_in_sweeps=15)
            summarize_obs(f"{tag} H7C_pdw_SU2", obs_pdw)
            vmc_pdw.save_checkpoint(ckpt_h7c)
            res_tp["H7C_p4_pdw_SU2"] = {"n_params": vmc_pdw.n_params, "G": vmc_pdw.n_sym, "obs": obs_pdw}
            all_results[tag] = res_tp
            save_json(out_path, all_results)
        else:
            vmc_pdw.load_checkpoint(ckpt_h7c)
            print(f"  [SKIP] Loaded existing {tag} H7C_p4_pdw_SU2", flush=True)

        # ------------------------------------------------------------------
        # 4. H7D: Uniform d-wave + Neel AFM (SU(2) S=0, 53p, G=8)
        # ------------------------------------------------------------------
        ckpt_h7d = f"checkpoints/pf_4x8_pbc_{tag}_H7D_unif_SU2.npz"
        vmc_unif = PfaffianHubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0, n_beta=4,
            spatial_perms=perms_x2, use_jastrow=True, use_spin_jastrow=False,
            use_dh=True, opt_F=True, F_tying_map=fmap_unif, seed=101
        )
        if "H7D_uniform_dwave_SU2" not in res_tp:
            print(f"\n--- [{tag}] H7D: uniform_dwave_2sub + SU(2) S=0 (53p, G=8) ---", flush=True)
            try:
                vmc_unif.load_checkpoint(f"checkpoints/vmc_4x8_pbc_{tag}_tied_uniform_dwave_2sub.npz")
            except Exception:
                F0 = build_bdg_pairing_matrix(lat, 14, 14, t=1.0, tp_eff=tp, delta_d=0.25, m_afm=0.35, mu_shift=-0.2)
                vmc_unif.set_F(F0)
            vmc_unif.optimize(
                n_steps=45, n_chains=16, n_samples_per_chain=120,
                lr_start=0.05, lr_end=0.015, diag_start=2e-2, diag_end=2e-3,
                max_fs_norm=0.05, print_every=15, avg_last=6
            )
            obs_unif = vmc_unif.measure_observables(n_chains=16, n_samples_per_chain=200, burn_in_sweeps=15)
            summarize_obs(f"{tag} H7D_unif_SU2", obs_unif)
            vmc_unif.save_checkpoint(ckpt_h7d)
            res_tp["H7D_uniform_dwave_SU2"] = {"n_params": vmc_unif.n_params, "G": vmc_unif.n_sym, "obs": obs_unif}
            all_results[tag] = res_tp
            save_json(out_path, all_results)

        # ------------------------------------------------------------------
        # 5. H8: Exact 1-Step Variational Lanczos on winning SU(2) state
        # ------------------------------------------------------------------
        if "H8_lanczos_winner" not in res_tp:
            cands = [
                ("H7A_p4_stripe_SU2", vmc_h7a, res_tp["H7A_p4_stripe_SU2"]["obs"]["E_per_site"]),
                ("H7B_gen_stripe_SU2", vmc_h7b, res_tp["H7B_gen_stripe_SU2"]["obs"]["E_per_site"]),
                ("H7C_p4_pdw_SU2", vmc_pdw, res_tp["H7C_p4_pdw_SU2"]["obs"]["E_per_site"]),
            ]
            cands.sort(key=lambda x: x[2])
            win_name, win_vmc, win_e = cands[0]
            print(f"\n--- [{tag}] H8: Exact 1-Step Lanczos on SU(2) Winner {win_name} (E0={win_e:.6f}) ---", flush=True)
            lres_win = win_vmc.compute_lanczos_1step(n_chains=16, n_samples_per_chain=160, burn_in_sweeps=15, thin_factor=1.1)
            print(
                f"  [LANCZOS {win_name}] ({lres_win['n_samples_total']} samples, {lres_win['elapsed']:.1f}s):\n"
                f"    E0/N    = {lres_win['E0_per_site']:.6f} +/- {lres_win['E0_err']:.6f} (var0/N = {lres_win['var0_per_site']:.4f})\n"
                f"    E_L1/N  = {lres_win['E_L1_per_site']:.6f} +/- {lres_win['E_L1_err']:.6f} (var1/N = {lres_win['var1_per_site']:.4f})\n"
                f"    E_ext/N = {lres_win['E_extrap_per_site']:.6f} +/- {lres_win['E_extrap_err']:.6f}\n"
                f"    mu2 chk = {lres_win['mu2_self_check_diff']:.3f} +/- {lres_win['mu2_self_check_err']:.3f}",
                flush=True,
            )
            res_tp["H8_lanczos_winner"] = {"source": win_name, **lres_win}
            all_results[tag] = res_tp
            save_json(out_path, all_results)

    print("\nALL 4x8 PBC SU(2) EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    run()
