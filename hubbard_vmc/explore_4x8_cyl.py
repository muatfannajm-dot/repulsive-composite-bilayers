"""
Step 3C: Open 4x8 Cylinder (OBC-x, PBC-y) Stripe vs d-Wave Superconductivity Study
(N = 32 sites, N_up = 14, N_dn = 14, exact hole doping delta = 1/8, U/t = 8.0, t'/t in {0.0, -0.2}).

Matches the exact open-cylinder geometry used in Simons Collaboration DMRG studies
(Zheng et al. Science 2017; Qin et al. PRX 2020; Xu et al. Science 2024):
  - Open x-boundaries eliminate magnetic wrap-around frustration -> cleanly resolves
    Period-8 filled stripes (lambda_c = 8, single AFM pi-phase shift across the hole domain wall)
    vs Period-4 half-filled stripes (lambda_c = 4, two hole stripes) vs uniform d-wave BCS.
  - Uses exact y-stripe sublattice tying (`y_stripe_afm_ry`: 200 F params, 235 total, Cholesky SR!)
    + clean hole-doped BdG initialization + G=4 (R_x x Z2) non-redundant symmetry projection
    + exact 1-step variational Lanczos!
  - Directly measures real-space hole profile n_h(x), staggered spin correlation
    (-1)^(x-x0) <S(x0,y).S(x,y)> (smoking-gun pi-phase shift!), S(q), N(q), and d-wave pairing.
"""

import json
import os
import numpy as np

from lattice import Lattice
from meanfield import build_bdg_pairing_matrix
from sublattice import make_y_stripe_afm_ry_tying
from vmc import HubbardVMC
from explore_4x8_pbc import serialize_obs, print_physics_summary


def build_cyl_rx_perms(lat: Lattice):
    """Exact spatial x-reflection on OBC-x, PBC-y cylinder (combined with Z2 -> G=4, non-redundant!)."""
    p_id = np.arange(lat.n_sites, dtype=np.int64)
    p_rx = np.zeros(lat.n_sites, dtype=np.int64)
    for i in range(lat.n_sites):
        x, y = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        p_rx[i] = lat.site(lat.lx - 1 - x, y)
    return [p_id, p_rx]


def run_cyl_4x8():
    os.makedirs("checkpoints", exist_ok=True)
    lat = Lattice(8, 4, bc_x="OBC", bc_y="PBC")
    fmap_ys, n_ys = make_y_stripe_afm_ry_tying(lat)
    rx_perms = build_cyl_rx_perms(lat)

    print("=" * 88)
    print("STEP 3C: 4x8 OPEN CYLINDER (OBC-x, PBC-y) STRIPE & d-WAVE COEXISTENCE STUDY")
    print(f"         Lattice={lat}, N_e=(14,14), n=0.875 (delta=1/8), U/t=8.0, tied F={n_ys}")
    print("=" * 88, flush=True)

    all_results = {}

    for tp in [0.0, -0.2]:
        tp_tag = "tp0" if tp == 0.0 else "tp-02"
        print(f"\n{'#' * 88}")
        print(f"### 4x8 CYLINDER (OBC-x, PBC-y) | U/t = 8.0 | n = 0.875 | t'/t = {tp:+.1f}")
        print(f"{'#' * 88}", flush=True)

        tp_res = {"tp": tp, "lattice": "4x8_CYL_OBCx_PBCy", "n_up": 14, "n_dn": 14, "U": 8.0}
        mu_sh = -0.20 if tp == 0.0 else -0.10

        basins = {
            "filled_stripe_p8": dict(
                tp_eff=tp, delta_d=0.10, m_afm=0.0, stripe_period=8, m_stripe=0.55, v_cdw=0.20,
                mu_shift=mu_sh, pdw_sign_flip=False, noise=0.0
            ),
            "half_stripe_p4_dwave": dict(
                tp_eff=tp, delta_d=0.22, m_afm=0.0, stripe_period=4, m_stripe=0.45, v_cdw=0.18,
                mu_shift=mu_sh, pdw_sign_flip=False, noise=0.0
            ),
            "uniform_dwave": dict(
                tp_eff=tp, delta_d=0.20, m_afm=0.25, stripe_period=0, m_stripe=0.0, v_cdw=0.0,
                mu_shift=mu_sh, pdw_sign_flip=False, noise=0.0
            ),
        }

        basin_models = {}
        basin_summary = {}
        for b_idx, (bname, bkwargs) in enumerate(basins.items()):
            F_init = build_bdg_pairing_matrix(lat, 14, 14, seed=500 + b_idx, **bkwargs)
            vmc_b = HubbardVMC(
                lat, 14, 14, t=1.0, tp=tp, U=8.0,
                use_jastrow=True, use_spin_jastrow=True, use_dh=True,
                n_rbm_hidden=0, opt_F=True, spin_flip_proj=True, spin_flip_chi=1.0,
                F_tying_map=fmap_ys, F_init=F_init, g_init=1.5, seed=600 + b_idx
            )
            print(f"\n  >> Cylinder Basin [{bname}] ({vmc_b.n_params} tied params, G=2, 110 SR steps):", flush=True)
            vmc_b.optimize_sr(
                n_steps=110, n_chains=8, n_samples_per_chain=350,
                burn_in_sweeps=8, thin_factor=0.8, p_exchange=0.25,
                lr=0.10, lr_end=0.012, diag_shift=2e-2, diag_shift_end=1e-3,
                max_fs_step=0.10, verbose=True, log_every=30
            )
            obs_b = vmc_b.measure_observables(
                n_chains=16, n_samples_per_chain=1500, burn_in_sweeps=12,
                thin_factor=1.1, p_exchange=0.25, measure_pairing=True, measure_sxy=True, pair_stride=8
            )
            print_physics_summary(f"Cyl {bname} (G=2)", obs_b)
            # Staggered spin correlation (-1)^(x-1) <S(1,y).S(x,y)> along x -> detects pi-phase shift!
            ss_x = np.zeros(8)
            for x in range(8):
                acc = 0.0
                for y in range(4):
                    acc += ((-1) ** (x - 1)) * obs_b["ss_corr"][lat.site(1, y), lat.site(x, y)]
                ss_x[x] = acc / 4.0
            print("    Staggered spin corr (-1)^(x-1) <S(1,y).S(x,y)>: "
                  + " ".join(f"{v:+.3f}" for v in ss_x), flush=True)

            basin_models[bname] = vmc_b
            basin_summary[bname] = {
                "n_params": vmc_b.n_params,
                "E_per_site": obs_b["E_per_site"],
                "E_err": obs_b["E_per_site_err"],
                "stag_ss_from_x1": ss_x.tolist(),
                "obs": serialize_obs(obs_b),
            }

        tp_res["basins"] = basin_summary
        winner_name = min(basin_summary, key=lambda k: basin_summary[k]["E_per_site"])
        print(f"\n  *** CYLINDER WINNER at t'={tp:+.1f}: {winner_name} "
              f"(E/N = {basin_summary[winner_name]['E_per_site']:.6f}) ***", flush=True)

        # Symmetry projection (G=4: R_x x Z2) + 1-Step Lanczos on winning cylinder state!
        vmc_w = basin_models[winner_name]
        vmc_sym = HubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=True, use_dh=True,
            n_rbm_hidden=0, opt_F=True,
            spin_flip_proj=True, spin_flip_chi=1.0,
            spatial_perms=rx_perms,
            F_tying_map=fmap_ys, F_init=vmc_w.F.copy(), g_init=vmc_w.g_gutz, seed=700
        )
        vmc_sym.v_jastrow = vmc_w.v_jastrow.copy()
        vmc_sym.vs_jastrow = vmc_w.vs_jastrow.copy()
        vmc_sym.alpha_dh = vmc_w.alpha_dh.copy()
        print(f"\n--- [Cylinder SymProj G=4 (R_x x Z2)] Fine-tuning {winner_name} (60 SR steps) ---", flush=True)
        vmc_sym.optimize_sr(
            n_steps=60, n_chains=8, n_samples_per_chain=350,
            burn_in_sweeps=6, thin_factor=0.8, p_exchange=0.25,
            lr=0.05, lr_end=0.008, diag_shift=1e-2, diag_shift_end=1e-3,
            max_fs_step=0.08, verbose=True, log_every=20
        )
        obs_sym = vmc_sym.measure_observables(
            n_chains=16, n_samples_per_chain=1500, burn_in_sweeps=10,
            thin_factor=1.1, p_exchange=0.25, measure_pairing=True, measure_sxy=True, pair_stride=8
        )
        print_physics_summary(f"Cyl SymProj(G=4) {winner_name}", obs_sym)
        ss_x_sym = np.zeros(8)
        for x in range(8):
            acc = 0.0
            for y in range(4):
                acc += ((-1) ** (x - 1)) * obs_sym["ss_corr"][lat.site(1, y), lat.site(x, y)]
            ss_x_sym[x] = acc / 4.0
        print("    Staggered spin corr (-1)^(x-1) <S(1,y).S(x,y)>: "
              + " ".join(f"{v:+.3f}" for v in ss_x_sym), flush=True)

        # Exact 1-step variational Lanczos on winning cylinder state!
        l_cyl = vmc_sym.compute_lanczos_1step(n_chains=16, n_samples_per_chain=250, burn_in_sweeps=10)
        print(f"  [Cyl Lanczos-1 ({winner_name})]: E0/N={l_cyl['E0_per_site']:.6f} +/- {l_cyl['E0_err']:.6f} "
              f"| E_L1/N={l_cyl['E_L1_per_site']:.6f} +/- {l_cyl['E_L1_err']:.6f} "
              f"| E_ext/N={l_cyl['E_extrap_per_site']:.6f} +/- {l_cyl['E_extrap_err']:.6f}", flush=True)

        vmc_sym.save_checkpoint(
            f"checkpoints/vmc_4x8_cyl_{tp_tag}_SymProj4.npz",
            metadata={"tp": tp, "winner": winner_name, "G": 4,
                      "E0_per_site": obs_sym["E_per_site"], "E_L1_per_site": l_cyl["E_L1_per_site"]}
        )
        tp_res["winner_symproj4"] = {
            "winner": winner_name,
            "G": 4,
            "stag_ss_from_x1": ss_x_sym.tolist(),
            "obs": serialize_obs(obs_sym),
            "lanczos_1step": l_cyl,
        }

        all_results[tp_tag] = tp_res
        with open("checkpoints/results_4x8_cyl.json", "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved checkpoints/results_4x8_cyl.json (completed {tp_tag})", flush=True)


if __name__ == "__main__":
    run_cyl_4x8()
