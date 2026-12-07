"""
Exact SU(2) Spin-Singlet (S=0) + R_x Parity Pfaffian mVMC + 1-Step Lanczos
on the 4x8 Open Cylinder (OBC-x, PBC-y, U/t=8, delta=1/8, Ne=14+14).

Eliminates the large S=2 spin contamination (<S^2> = 2.13 - 2.79 in Phase 1)
to obtain exact singlet energies, real-space hole profiles n_h(x),
AFM pi-phase shift, and long-range d-wave pairing up to r = 7.28.
"""

import json
import numpy as np

from lattice import Lattice
from sublattice import make_y_stripe_afm_ry_tying
from pfaffian_vmc import PfaffianHubbardVMC


def build_cyl_rx_perms(lat: Lattice):
    p_id = np.arange(lat.n_sites, dtype=np.int64)
    p_rx = np.empty(lat.n_sites, dtype=np.int64)
    for i in range(lat.n_sites):
        x, y = int(lat.coords[i, 0]), int(lat.coords[i, 1])
        p_rx[i] = lat.site(lat.lx - 1 - x, y)
    return [(p_id, 1.0), (p_rx, 1.0)]


def run():
    lat = Lattice(8, 4, bc_x="OBC", bc_y="PBC")
    fmap_cyl, _ = make_y_stripe_afm_ry_tying(lat)
    perms_rx = build_cyl_rx_perms(lat)
    results = {}

    for tag, tp in [("tp0", 0.0), ("tp-02", -0.2)]:
        print(f"\n{'='*76}")
        print(f"4x8 OPEN CYLINDER (OBC-x, PBC-y) — EXACT SU(2) S=0 x Rx (G=8) | tp = {tp}")
        print(f"{'='*76}", flush=True)

        vmc = PfaffianHubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0, n_beta=4,
            spatial_perms=perms_rx, use_jastrow=True, use_spin_jastrow=False,
            use_dh=True, opt_F=True, F_tying_map=fmap_cyl, seed=707
        )
        vmc.load_checkpoint(f"checkpoints/vmc_4x8_cyl_{tag}_SymProj4.npz")
        print(f"  Warm-started from Phase 1 cylinder checkpoint ({vmc.n_params} params, G={vmc.n_sym})", flush=True)

        vmc.optimize(
            n_steps=65, n_chains=16, n_samples_per_chain=120,
            lr_start=0.04, lr_end=0.012, diag_start=2e-2, diag_end=3e-3,
            max_fs_norm=0.045, print_every=15, avg_last=6
        )
        obs = vmc.measure_observables(n_chains=16, n_samples_per_chain=160, burn_in_sweeps=15)
        lres = vmc.compute_lanczos_1step(n_chains=16, n_samples_per_chain=180, burn_in_sweeps=15, thin_factor=1.1)

        n_arr = np.array(obs["n_site"]).reshape(4, 8)
        nh_x = (1.0 - n_arr.mean(axis=0)).tolist()
        ss = np.array(obs["ss_corr"])
        stag_ss = []
        for x in range(8):
            acc = 0.0
            for y in range(4):
                acc += ss[lat.site(1, y), lat.site(x, y)]
            stag_ss.append(float(((-1) ** (x - 1)) * acc / 4.0))

        sq = np.array(obs["S_q"])
        pd = obs["P_d_by_r"]
        pde = obs["P_d_err_by_r"]
        print(
            f"  [CYL SU(2) Bare] E/N = {obs['E_per_site']:.6f} +/- {obs['E_per_site_err']:.6f} "
            f"| var/N = {obs['E_var_per_site']:.4f} | D/N = {obs['double_occ']:.5f} "
            f"| <S^2> = {obs['S_total_sq']:.5f} +/- {obs['S_total_sq_err']:.5f}",
            flush=True,
        )
        print(f"    n_h(x) = {[round(v, 4) for v in nh_x]}", flush=True)
        print(f"    S(pi,pi)={sq[4,2]:.4f}, S(3pi/4,pi)={sq[3,2]:.4f}", flush=True)
        print(
            f"    Pd(4)={pd['4.0']:.5f}+/-{pde['4.0']:.5f}, "
            f"Pd(5)={pd['5.0']:.5f}+/-{pde['5.0']:.5f}, "
            f"Pd(6)={pd['6.0']:.5f}+/-{pde['6.0']:.5f}",
            flush=True,
        )
        print(
            f"  [CYL SU(2) L1]   E0/N = {lres['E0_per_site']:.6f} +/- {lres['E0_err']:.6f} "
            f"| E_L1/N = {lres['E_L1_per_site']:.6f} +/- {lres['E_L1_err']:.6f} "
            f"| var1/N = {lres['var1_per_site']:.4f} | E_ext/N = {lres['E_extrap_per_site']:.6f} +/- {lres['E_extrap_err']:.6f}",
            flush=True,
        )

        vmc.save_checkpoint(f"checkpoints/pf_4x8_cyl_{tag}_SU2_Rx.npz")
        results[tag] = {
            "tp": tp,
            "n_params": vmc.n_params,
            "G": vmc.n_sym,
            "nh_x": nh_x,
            "stag_ss_from_x1": stag_ss,
            "obs": obs,
            "lanczos_1step": lres,
        }

    with open("checkpoints/results_4x8_cyl_su2.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved checkpoints/results_4x8_cyl_su2.json")


if __name__ == "__main__":
    run()
