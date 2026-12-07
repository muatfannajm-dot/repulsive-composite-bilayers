"""
Isotropic 6x6 Full-2D PBC Torus Exploration (N = 36, N_up = N_dn = 16, n = 0.8889,
delta = 1/9 = 0.1111, Hilbert dim = 5.34 x 10^19) at U/t = 8.0, t'/t in {0.0, -0.2}.

Uses exact SU(2) S=0 + spatial projection Pfaffian mVMC + 1-Step Lanczos to test
stripe vs d-wave competition on an isotropic square lattice with ZERO aspect-ratio bias:
  - uniform_dwave_2sub (38 F + corr = 53 params, N_beta=3 x 2-sub = G=6)
  - 2x2_dwave_afm      (72 F + corr = 87 params, N_beta=3 x 4-trans = G=12)
  - p3_stripe_pi       (84 F + corr = 99 params, N_beta=3 x 3x-trans x Rx = G=18, lambda_c=3, lambda_s=6)
"""

import json
import numpy as np

from lattice import Lattice
from meanfield import build_bdg_pairing_matrix
from sublattice import (
    make_uniform_2sub_tying,
    make_2x2_sublattice_tying,
    make_p3_stripe_tying,
)
from pfaffian_vmc import PfaffianHubbardVMC


def build_perms_2sub(lat: Lattice):
    p_id = np.arange(lat.n_sites, dtype=np.int64)
    p_tx = np.array([lat.site((int(lat.coords[i, 0]) + 1) % lat.lx, int(lat.coords[i, 1])) for i in range(lat.n_sites)], dtype=np.int64)
    return [(p_id, 1.0), (p_tx, 1.0)]


def build_perms_2x2(lat: Lattice):
    perms = []
    for dx in range(2):
        for dy in range(2):
            p = np.array([
                lat.site((int(lat.coords[i, 0]) + dx) % lat.lx, (int(lat.coords[i, 1]) + dy) % lat.ly)
                for i in range(lat.n_sites)
            ], dtype=np.int64)
            perms.append((p, 1.0))
    return perms


def build_perms_p3_rx(lat: Lattice):
    perms = []
    for dx in range(3):
        p = np.array([lat.site((int(lat.coords[i, 0]) + dx) % lat.lx, int(lat.coords[i, 1])) for i in range(lat.n_sites)], dtype=np.int64)
        pr = np.array([lat.site((lat.lx - 1 - int(lat.coords[i, 0]) + dx) % lat.lx, int(lat.coords[i, 1])) for i in range(lat.n_sites)], dtype=np.int64)
        perms.append((p, 1.0))
        perms.append((pr, 1.0))
    return perms


def run():
    lat = Lattice(6, 6, bc_x="PBC", bc_y="PBC")
    fmap_unif, _ = make_uniform_2sub_tying(lat)
    fmap_2x2, _ = make_2x2_sublattice_tying(lat)
    fmap_p3, _ = make_p3_stripe_tying(lat, pi_phase_shift=True)

    perms_2sub = build_perms_2sub(lat)
    perms_2x2 = build_perms_2x2(lat)
    perms_p3 = build_perms_p3_rx(lat)

    results = {}
    out_path = "checkpoints/results_6x6_pbc_su2.json"

    for tag, tp in [("tp0", 0.0), ("tp-02", -0.2)]:
        print(f"\n{'#'*78}")
        print(f"6x6 ISOTROPIC SQUARE PBC TORUS (n=32/36=0.889) — SU(2) S=0 PFAFFIAN | t'/t = {tp}")
        print(f"{'#'*78}", flush=True)
        res_tp = {"tp": tp, "lattice": "6x6_PBC", "n_up": 16, "n_dn": 16, "U": 8.0, "n_beta": 3}

        configs = [
            (
                "uniform_dwave_2sub", fmap_unif, perms_2sub,
                build_bdg_pairing_matrix(lat, 16, 16, t=1.0, tp_eff=tp, delta_d=0.25, m_afm=0.35, mu_shift=-0.2),
                50,
            ),
            (
                "plaquette_2x2_dwave", fmap_2x2, perms_2x2,
                build_bdg_pairing_matrix(lat, 16, 16, t=1.0, tp_eff=tp, delta_d=0.25, m_afm=0.35, mu_shift=-0.2, noise=0.03),
                55,
            ),
            (
                "stripe_p3_pi_dwave", fmap_p3, perms_p3,
                build_bdg_pairing_matrix(lat, 16, 16, t=1.0, tp_eff=tp, delta_d=0.20, stripe_period=3, m_stripe=0.45, v_cdw=0.25, mu_shift=-0.2),
                60,
            ),
        ]

        best_vmc = None
        best_name = None
        best_e = 1e9

        for name, fmap, perms, F0, n_steps in configs:
            print(f"\n--- [{tag}] 6x6 {name} (G={len(perms)*3}) ---", flush=True)
            vmc = PfaffianHubbardVMC(
                lat, 16, 16, t=1.0, tp=tp, U=8.0, n_beta=3,
                spatial_perms=perms, use_jastrow=True, use_spin_jastrow=False,
                use_dh=True, opt_F=True, F_tying_map=fmap, seed=606
            )
            vmc.set_F(F0)
            vmc.g_gutz = 1.0
            vmc.optimize(
                n_steps=n_steps, n_chains=16, n_samples_per_chain=100,
                lr_start=0.06, lr_end=0.015, diag_start=3e-2, diag_end=3e-3,
                max_fs_norm=0.055, print_every=15, avg_last=6
            )
            obs = vmc.measure_observables(n_chains=16, n_samples_per_chain=120, burn_in_sweeps=15)
            sq = np.array(obs["S_q"])
            pd = obs["P_d_by_r"]
            pde = obs["P_d_err_by_r"]
            pxy = obs["Phi_xy_by_r"]
            pxye = obs["Phi_xy_err_by_r"]
            print(
                f"  [6x6 {name}] E/N = {obs['E_per_site']:.6f} +/- {obs['E_per_site_err']:.6f} "
                f"| var/N = {obs['E_var_per_site']:.4f} | D/N = {obs['double_occ']:.5f} "
                f"| <S^2> = {obs['S_total_sq']:.5f} +/- {obs['S_total_sq_err']:.5f}",
                flush=True,
            )
            print(
                f"    S(pi,pi)={sq[3,3]:.4f}, S(2pi/3,pi)={sq[2,3]:.4f}, "
                f"Pd(2)={pd['2.0']:.5f}, Pd(3)={pd['3.0']:.5f}+/-{pde['3.0']:.5f}, "
                f"Pd(3.61)={pd['3.605551']:.5f}+/-{pde['3.605551']:.5f}, "
                f"Pd(4.24)={pd['4.242641']:.5f}+/-{pde['4.242641']:.5f}, "
                f"Phi_xy(3)={pxy['3.0']:.5f}+/-{pxye['3.0']:.5f}",
                flush=True,
            )
            vmc.save_checkpoint(f"checkpoints/pf_6x6_pbc_{tag}_{name}_SU2.npz")
            res_tp[name] = {"n_params": vmc.n_params, "G": vmc.n_sym, "obs": obs}
            results[tag] = res_tp
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            if obs["E_per_site"] < best_e:
                best_e = obs["E_per_site"]
                best_vmc = vmc
                best_name = name

        # Exact 1-step Lanczos on 6x6 winner
        print(f"\n--- [{tag}] 6x6 Exact 1-Step Lanczos on winner {best_name} ---", flush=True)
        lres = best_vmc.compute_lanczos_1step(n_chains=16, n_samples_per_chain=120, burn_in_sweeps=15, thin_factor=1.1)
        print(
            f"  [6x6 LANCZOS {best_name}] ({lres['n_samples_total']} samples, {lres['elapsed']:.1f}s):\n"
            f"    E0/N    = {lres['E0_per_site']:.6f} +/- {lres['E0_err']:.6f} (var0/N = {lres['var0_per_site']:.4f})\n"
            f"    E_L1/N  = {lres['E_L1_per_site']:.6f} +/- {lres['E_L1_err']:.6f} (var1/N = {lres['var1_per_site']:.4f})\n"
            f"    E_ext/N = {lres['E_extrap_per_site']:.6f} +/- {lres['E_extrap_err']:.6f}",
            flush=True,
        )
        res_tp["lanczos_winner"] = {"source": best_name, **lres}
        results[tag] = res_tp
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved progress to {out_path}", flush=True)

    print("\nALL 6x6 PBC SU(2) EXPERIMENTS COMPLETE!")


if __name__ == "__main__":
    run()
