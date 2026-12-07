"""
High-Statistics Exact 1-Step Variational Lanczos Refinement on Saved 4x8 PBC H5 Checkpoints.

Loads the converged K=(0,0) x Z2 symmetry-projected (G=16) checkpoints for both
t'/t = 0.0 (H5A) and t'/t = -0.2 (H5B) and computes tight jackknife error bars
(6,400 independent samples across 16 chains) for:
  - Bare VMC energy E0/N and variance var0/N
  - Exact strictly variational 1-step Lanczos bound E_L1/N >= E_exact and var1/N
  - Sorella-Imada zero-variance extrapolation E_extrap/N
"""

import json
import numpy as np

from lattice import Lattice
from sublattice import make_p4_stripe_tying, make_y_stripe_afm_ry_tying
from vmc import HubbardVMC
from explore_4x8_deep import build_x_trans_perms


def load_checkpoint_into_vmc(vmc: HubbardVMC, path: str):
    data = np.load(path, allow_pickle=True)
    vmc.g_gutz = float(data["g_gutz"])
    vmc.v_jastrow = data["v_jastrow"].copy()
    vmc.vs_jastrow = data["vs_jastrow"].copy()
    vmc.alpha_dh = data["alpha_dh"].copy()
    vmc.F = data["F"].copy()
    if vmc.F_tying_map is not None:
        flat_map = vmc.F_tying_map.ravel()
        cnts = np.maximum(vmc.P_tie.sum(axis=0), 1.0)
        vmc.F_tied = (vmc.F.ravel() @ vmc.P_tie) / cnts
        vmc.F = vmc.F_tied[vmc.F_tying_map]


def run():
    lat = Lattice(8, 4, bc_x="PBC", bc_y="PBC")
    fmap_p4, _ = make_p4_stripe_tying(lat, pi_phase_shift=True)
    fmap_ys, _ = make_y_stripe_afm_ry_tying(lat)
    perms_p4_full = build_x_trans_perms(lat, n_shifts=4, include_rx=True)
    perms_x8 = build_x_trans_perms(lat, n_shifts=8, include_rx=False)

    jobs = [
        ("tp0_H5A_G16",   0.0, fmap_p4, perms_p4_full, "checkpoints/vmc_4x8_pbc_tp0_H5A_p4_K0_G16.npz"),
        ("tp0_H5B_G16",   0.0, fmap_ys, perms_x8,      "checkpoints/vmc_4x8_pbc_tp0_H5B_gen_K0_G16.npz"),
        ("tp-02_H5B_G16", -0.2, fmap_ys, perms_x8,      "checkpoints/vmc_4x8_pbc_tp-02_H5B_gen_K0_G16.npz"),
    ]

    results = {}
    for name, tp, fmap, perms, ckpt in jobs:
        vmc = HubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=True, use_dh=True,
            n_rbm_hidden=0, opt_F=True, spin_flip_proj=True, spin_flip_chi=1.0,
            spatial_perms=perms, F_tying_map=fmap, seed=905
        )
        load_checkpoint_into_vmc(vmc, ckpt)
        # Ensure every single walker starts on a strictly non-nodal configuration (|Z| > 1e-6)
        from vmc import _build_M_and_inv, _compute_branch_weights
        vmc._ensure_walkers(16)
        F_sym = vmc._build_F_sym()
        M_tmp = np.empty((vmc.n_sym, vmc.n_up, vmc.n_up), dtype=np.float64)
        Minv_tmp = np.empty_like(M_tmp)
        ld_tmp = np.empty(vmc.n_sym, dtype=np.float64)
        sg_tmp = np.empty(vmc.n_sym, dtype=np.float64)
        w_tmp = np.empty(vmc.n_sym, dtype=np.float64)
        for c in range(16):
            while True:
                _build_M_and_inv(F_sym, vmc.walkers_up[c], vmc.walkers_dn[c], M_tmp, Minv_tmp, ld_tmp, sg_tmp)
                Z = _compute_branch_weights(vmc.chi_sym, ld_tmp, sg_tmp, w_tmp)
                if abs(Z) > 1e-6:
                    break
                perm = vmc.rng.permutation(vmc.N)
                vmc.walkers_up[c] = perm[:vmc.n_up]
                rem = perm[vmc.n_up:]
                vmc.walkers_dn[c] = rem[:vmc.n_dn] if len(rem) >= vmc.n_dn else np.concatenate([rem, perm[:vmc.n_dn - len(rem)]])
        lres = vmc.compute_lanczos_1step(
            n_chains=16, n_samples_per_chain=250, burn_in_sweeps=20, thin_factor=1.1
        )
        print(f"\n[{name}] ({lres['n_samples_total']} samples, {lres['elapsed']:.1f}s):", flush=True)
        print(f"  E0/N     = {lres['E0_per_site']:.6f} +/- {lres['E0_err']:.6f}  (var0/N = {lres['var0_per_site']:.4f})", flush=True)
        print(f"  E_L1/N   = {lres['E_L1_per_site']:.6f} +/- {lres['E_L1_err']:.6f}  (var1/N = {lres['var1_per_site']:.4f})", flush=True)
        print(f"  E_ext/N  = {lres['E_extrap_per_site']:.6f} +/- {lres['E_extrap_err']:.6f}", flush=True)
        print(f"  mu2 chk  = |diff| {lres['mu2_self_check_diff']:.3f} +/- {lres['mu2_self_check_err']:.3f}", flush=True)
        results[name] = lres

    with open("checkpoints/lanczos_4x8_pbc_highstat.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved checkpoints/lanczos_4x8_pbc_highstat.json")


if __name__ == "__main__":
    run()
