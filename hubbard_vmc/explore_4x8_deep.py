"""
Step 3B: Deep Sublattice-Tied mVMC + Full Momentum Symmetry Projection + Exact 1-Step Lanczos
on the 4x8 PBC Torus (N=32, N_e=(14,14), exact delta=1/8, U/t=8.0, t'/t in {0.0, -0.2}).

Key Algorithmic Breakthroughs Tested Here (motivated by Step 3A diagnostics):
  1. Hole-doped chemical potential shift (mu_shift = -0.2) + clean BdG init (noise = 0)
     eliminates artificial Dirac-node occupation, boosting fixed-F baseline from -0.672 -> -0.723.
  2. Exact Group-Orbit Sublattice Tying (sublattice.py):
       - uniform_2sub:    32 F params ( 67 total -> P/N_s = 0.02!)
       - p4_stripe_pi:   108 F params (143 total -> P/N_s = 0.04!)
       - y_stripe_afm_ry:200 F params (235 total -> P/N_s = 0.07!)
     Eliminates Marchenko-Pastur Fisher-matrix overfitting of unrestricted 1077p (P/N_s = 0.45)
     and switches SR to exact 2ms Cholesky solves!
  3. Non-Redundant Momentum Projection along the stripe axis (G=16: 8 x-translations x Z2,
     or 4 x-translations x 2 x-reflections x Z2 for period-4 stripes -> exact K=(0,0) & S=even!).
  4. Exact Strictly Variational 1-Step Lanczos |Psi_1(alpha)> = (1 + alpha*H)|Psi_0>
     yielding strict upper bound E_L1 >= E_exact, variance sigma_1^2, and Sorella-Imada
     zero-variance extrapolation E(sigma^2 -> 0).
"""

import json
import os
import time
import numpy as np

from lattice import Lattice
from meanfield import build_bdg_pairing_matrix
from sublattice import (
    make_uniform_2sub_tying,
    make_p4_stripe_tying,
    make_y_stripe_afm_ry_tying,
)
from vmc import HubbardVMC
from explore_4x8_pbc import serialize_obs, print_physics_summary


def build_x_trans_perms(lat: Lattice, n_shifts: int = 8, include_rx: bool = False):
    """Build x-translation permutations T_x^m (m=0..n_shifts-1) and optional x-reflection R_x."""
    perms = []
    rx_list = (1, -1) if include_rx else (1,)
    for rx in rx_list:
        for tx in range(n_shifts):
            p = np.zeros(lat.n_sites, dtype=np.int64)
            for i in range(lat.n_sites):
                x, y = int(lat.coords[i, 0]), int(lat.coords[i, 1])
                nx = (x + tx) % lat.lx if rx == 1 else ((lat.lx - 1 - x) + tx) % lat.lx
                p[i] = lat.site(nx, y)
            perms.append(p)
    return perms


def run_deep_4x8_pbc():
    os.makedirs("checkpoints", exist_ok=True)
    lat = Lattice(8, 4, bc_x="PBC", bc_y="PBC")

    fmap_u2, n_u2 = make_uniform_2sub_tying(lat)
    fmap_p4, n_p4 = make_p4_stripe_tying(lat, pi_phase_shift=True)
    fmap_ys, n_ys = make_y_stripe_afm_ry_tying(lat)

    # Non-redundant momentum projections:
    # For p4_stripe_pi (where T_x^4 == S_flip and T_y == S_flip):
    #   4 x-translations (tx=0,1,2,3) x 2 x-reflections x Z2 = G=16 -> FULL K=(0,0) x C2v x S=even!
    perms_p4_full = build_x_trans_perms(lat, n_shifts=4, include_rx=True)
    # For general y_stripe_afm_ry (arbitrary period along x, T_y == S_flip):
    #   8 x-translations (tx=0..7) x Z2 = G=16 -> FULL 2D K=(0,0) x S=even!
    perms_x8 = build_x_trans_perms(lat, n_shifts=8, include_rx=False)

    print("=" * 88)
    print("STEP 3B: DEEP SUBLATTICE-TIED mVMC + K=(0,0) PROJECTION + 1-STEP LANCZOS (4x8 PBC)")
    print(f"         Lattice={lat}, N_e=(14,14), n=0.875 (delta=1/8), U/t=8.0")
    print(f"         Sublattice F params: uniform_2sub={n_u2}, p4_stripe_pi={n_p4}, y_stripe_afm_ry={n_ys}")
    print("=" * 88, flush=True)

    all_res = {}

    for tp in [0.0, -0.2]:
        tp_tag = "tp0" if tp == 0.0 else "tp-02"
        print(f"\n{'#' * 88}")
        print(f"### 4x8 PBC TORUS (DEEP SUBLATTICE) | U/t = 8.0 | n = 0.875 | t'/t = {tp:+.1f}")
        print(f"{'#' * 88}", flush=True)

        tp_res = {"tp": tp, "lattice": "4x8_PBC", "n_up": 14, "n_dn": 14, "U": 8.0}

        # ---------------------------------------------------------------------
        # 1. Clean Phase Competition with Exact Sublattice Tying (G=2, Cholesky SR!)
        # ---------------------------------------------------------------------
        mu_sh = -0.20 if tp == 0.0 else -0.10
        configs = {
            "uniform_dwave_2sub": (
                fmap_u2,
                dict(tp_eff=tp, delta_d=0.18, m_afm=0.25, mu_shift=mu_sh, noise=0.0),
            ),
            "stripe_p4_dwave_108": (
                fmap_p4,
                dict(tp_eff=tp, delta_d=0.22, stripe_period=4, m_stripe=0.45, v_cdw=0.18,
                     mu_shift=mu_sh, pdw_sign_flip=False, noise=0.0),
            ),
            "stripe_p4_pdw_108": (
                fmap_p4,
                dict(tp_eff=tp, delta_d=0.25, stripe_period=4, m_stripe=0.45, v_cdw=0.18,
                     mu_shift=mu_sh, pdw_sign_flip=True, noise=0.0),
            ),
            "general_stripe_200": (
                fmap_ys,
                dict(tp_eff=tp, delta_d=0.18, stripe_period=4, m_stripe=0.40, v_cdw=0.15,
                     mu_shift=mu_sh, pdw_sign_flip=False, noise=0.0),
            ),
        }

        models = {}
        phase_obs = {}

        for idx, (cname, (fmap, bdg_kw)) in enumerate(configs.items()):
            F0 = build_bdg_pairing_matrix(lat, 14, 14, seed=42 + idx, **bdg_kw)
            vmc = HubbardVMC(
                lat, 14, 14, t=1.0, tp=tp, U=8.0,
                use_jastrow=True, use_spin_jastrow=True, use_dh=True,
                n_rbm_hidden=0, opt_F=True,
                spin_flip_proj=True, spin_flip_chi=1.0,
                F_tying_map=fmap, F_init=F0, g_init=1.5, seed=100 + idx
            )
            print(f"\n--- Phase [{cname}] (tied params={vmc.n_params}, G=2, Cholesky SR) ---", flush=True)
            # Stage 1: Fast warm-up of correlators + F (120 steps, 3200 samples/step -> P/N_s <= 0.07!)
            vmc.optimize_sr(
                n_steps=120, n_chains=8, n_samples_per_chain=400,
                burn_in_sweeps=8, thin_factor=0.8, p_exchange=0.25,
                lr=0.10, lr_end=0.012, diag_shift=2e-2, diag_shift_end=1e-3,
                max_fs_step=0.10, verbose=True, log_every=30
            )
            obs = vmc.measure_observables(
                n_chains=16, n_samples_per_chain=1500, burn_in_sweeps=12,
                thin_factor=1.1, p_exchange=0.25, measure_pairing=True, measure_sxy=True, pair_stride=8
            )
            print_physics_summary(f"Tied G=2 [{cname}]", obs)
            vmc.save_checkpoint(f"checkpoints/vmc_4x8_pbc_{tp_tag}_tied_{cname}.npz",
                                metadata={"tp": tp, "phase": cname, "E_per_site": obs["E_per_site"]})
            models[cname] = vmc
            phase_obs[cname] = obs

        tp_res["tied_G2_phases"] = {
            k: {"n_params": models[k].n_params, "obs": serialize_obs(v)}
            for k, v in phase_obs.items()
        }

        # Pick best stripe state and uniform state for full K=(0,0) momentum projection!
        best_p4 = min(["stripe_p4_dwave_108", "stripe_p4_pdw_108"],
                      key=lambda k: phase_obs[k]["E_per_site"])
        best_overall = min(phase_obs.keys(), key=lambda k: phase_obs[k]["E_per_site"])
        print(f"\n  *** TIED G=2 SUMMARY at t'={tp:+.1f}:", flush=True)
        for k, v in phase_obs.items():
            print(f"      {k:22s} ({models[k].n_params:3d}p): E/N = {v['E_per_site']:.6f} +/- {v['E_per_site_err']:.6f} "
                  f"| var/N = {v['E_var_per_site']:.4f} | <S^2> = {v['S_total_sq']:.3f}", flush=True)

        # ---------------------------------------------------------------------
        # 2. H5A: FULL K=(0,0) x C2v x S=even Momentum Projection (G=16) on best p4 stripe!
        # ---------------------------------------------------------------------
        m_p4 = models[best_p4]
        print(f"\n--- [H5A] FULL K=(0,0) x C2v x Z2 Projection (G=16) on {best_p4} (143p) ---", flush=True)
        vmc_proj_p4 = HubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=True, use_dh=True,
            n_rbm_hidden=0, opt_F=True,
            spin_flip_proj=True, spin_flip_chi=1.0,
            spatial_perms=perms_p4_full,
            F_tying_map=fmap_p4, F_init=m_p4.F.copy(), g_init=m_p4.g_gutz, seed=301
        )
        vmc_proj_p4.v_jastrow = m_p4.v_jastrow.copy()
        vmc_proj_p4.vs_jastrow = m_p4.vs_jastrow.copy()
        vmc_proj_p4.alpha_dh = m_p4.alpha_dh.copy()
        vmc_proj_p4.optimize_sr(
            n_steps=70, n_chains=8, n_samples_per_chain=250,
            burn_in_sweeps=6, thin_factor=0.8, p_exchange=0.25,
            lr=0.06, lr_end=0.01, diag_shift=1.5e-2, diag_shift_end=1e-3,
            max_fs_step=0.09, verbose=True, log_every=15
        )
        obs_p4_proj = vmc_proj_p4.measure_observables(
            n_chains=16, n_samples_per_chain=1200, burn_in_sweeps=10,
            thin_factor=1.0, p_exchange=0.25, measure_pairing=True, measure_sxy=True, pair_stride=10
        )
        print_physics_summary(f"H5A K=(0,0)xC2v (G=16) [{best_p4}]", obs_p4_proj)
        vmc_proj_p4.save_checkpoint(f"checkpoints/vmc_4x8_pbc_{tp_tag}_H5A_p4_K0_G16.npz",
                                    metadata={"tp": tp, "stage": "H5A", "G": 16, "E_per_site": obs_p4_proj["E_per_site"]})
        tp_res["H5A_p4_K0_G16"] = {"source": best_p4, "n_params": vmc_proj_p4.n_params, "G": 16,
                                   "obs": serialize_obs(obs_p4_proj)}

        # ---------------------------------------------------------------------
        # 3. H5B: FULL K=(0,0) x Z2 Projection (G=16: 8 x-trans x Z2) on general_stripe_200!
        # ---------------------------------------------------------------------
        m_ys = models["general_stripe_200"]
        print(f"\n--- [H5B] FULL K=(0,0) x Z2 Projection (G=16: 8 x-trans x Z2) on general_stripe_200 (235p) ---", flush=True)
        vmc_proj_ys = HubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=True, use_dh=True,
            n_rbm_hidden=0, opt_F=True,
            spin_flip_proj=True, spin_flip_chi=1.0,
            spatial_perms=perms_x8,
            F_tying_map=fmap_ys, F_init=m_ys.F.copy(), g_init=m_ys.g_gutz, seed=302
        )
        vmc_proj_ys.v_jastrow = m_ys.v_jastrow.copy()
        vmc_proj_ys.vs_jastrow = m_ys.vs_jastrow.copy()
        vmc_proj_ys.alpha_dh = m_ys.alpha_dh.copy()
        vmc_proj_ys.optimize_sr(
            n_steps=70, n_chains=8, n_samples_per_chain=250,
            burn_in_sweeps=6, thin_factor=0.8, p_exchange=0.25,
            lr=0.06, lr_end=0.01, diag_shift=1.5e-2, diag_shift_end=1e-3,
            max_fs_step=0.09, verbose=True, log_every=15
        )
        obs_ys_proj = vmc_proj_ys.measure_observables(
            n_chains=16, n_samples_per_chain=1200, burn_in_sweeps=10,
            thin_factor=1.0, p_exchange=0.25, measure_pairing=True, measure_sxy=True, pair_stride=10
        )
        print_physics_summary("H5B K=(0,0)xZ2 (G=16) [general_stripe_200]", obs_ys_proj)
        vmc_proj_ys.save_checkpoint(f"checkpoints/vmc_4x8_pbc_{tp_tag}_H5B_gen_K0_G16.npz",
                                    metadata={"tp": tp, "stage": "H5B", "G": 16, "E_per_site": obs_ys_proj["E_per_site"]})
        tp_res["H5B_gen_K0_G16"] = {"source": "general_stripe_200", "n_params": vmc_proj_ys.n_params, "G": 16,
                                    "obs": serialize_obs(obs_ys_proj)}

        # ---------------------------------------------------------------------
        # 4. H6: Exact Strictly Variational 1-Step Lanczos |Psi_1> = (1 + a*H)|Psi_0>
        #    Run on BOTH best G=2 state (ultra-fast, huge statistics) AND best G=16 projected state!
        # ---------------------------------------------------------------------
        print(f"\n--- [H6] Exact Strictly Variational 1-Step Lanczos (|Psi_1> = (1 + a*H)|Psi_0>) ---", flush=True)
        # First on best G=2 state (16 chains x 300 samples = 4800 samples)
        l_g2 = models[best_overall].compute_lanczos_1step(
            n_chains=16, n_samples_per_chain=300, burn_in_sweeps=10, thin_factor=1.2
        )
        print(f"  [H6-G2 ({best_overall})] ({l_g2['n_samples_total']} samples, {l_g2['elapsed']:.1f}s):", flush=True)
        print(f"    E0/N     = {l_g2['E0_per_site']:.6f} +/- {l_g2['E0_err']:.6f}  (var0/N = {l_g2['var0_per_site']:.4f})", flush=True)
        print(f"    E_L1/N   = {l_g2['E_L1_per_site']:.6f} +/- {l_g2['E_L1_err']:.6f}  (var1/N = {l_g2['var1_per_site']:.4f}) [STRICT VARIATIONAL BOUND]", flush=True)
        print(f"    E_ext/N  = {l_g2['E_extrap_per_site']:.6f} +/- {l_g2['E_extrap_err']:.6f}  [Zero-Variance Extrapolation]", flush=True)
        print(f"    mu2 check: |diff| = {l_g2['mu2_self_check_diff']:.3f} +/- {l_g2['mu2_self_check_err']:.3f}", flush=True)

        # Second on best G=16 projected state!
        best_proj_vmc = vmc_proj_p4 if obs_p4_proj["E_per_site"] < obs_ys_proj["E_per_site"] else vmc_proj_ys
        best_proj_name = "H5A_p4_K0_G16" if obs_p4_proj["E_per_site"] < obs_ys_proj["E_per_site"] else "H5B_gen_K0_G16"
        l_g16 = best_proj_vmc.compute_lanczos_1step(
            n_chains=16, n_samples_per_chain=120, burn_in_sweeps=8, thin_factor=1.0
        )
        print(f"  [H6-G16 ({best_proj_name})] ({l_g16['n_samples_total']} samples, {l_g16['elapsed']:.1f}s):", flush=True)
        print(f"    E0/N     = {l_g16['E0_per_site']:.6f} +/- {l_g16['E0_err']:.6f}  (var0/N = {l_g16['var0_per_site']:.4f})", flush=True)
        print(f"    E_L1/N   = {l_g16['E_L1_per_site']:.6f} +/- {l_g16['E_L1_err']:.6f}  (var1/N = {l_g16['var1_per_site']:.4f}) [STRICT VARIATIONAL BOUND]", flush=True)
        print(f"    E_ext/N  = {l_g16['E_extrap_per_site']:.6f} +/- {l_g16['E_extrap_err']:.6f}  [Zero-Variance Extrapolation]", flush=True)
        print(f"    mu2 check: |diff| = {l_g16['mu2_self_check_diff']:.3f} +/- {l_g16['mu2_self_check_err']:.3f}", flush=True)

        tp_res["H6_lanczos_G2"] = {"source": best_overall, **l_g2}
        tp_res["H6_lanczos_G16"] = {"source": best_proj_name, **l_g16}

        all_res[tp_tag] = tp_res
        with open("checkpoints/results_4x8_pbc_deep.json", "w") as f:
            json.dump(all_res, f, indent=2)
        print(f"\nSaved checkpoints/results_4x8_pbc_deep.json (completed {tp_tag})", flush=True)


if __name__ == "__main__":
    run_deep_4x8_pbc()
