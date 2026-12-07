"""
Validate SU(2) Spin-Singlet (S=0) + Full 2D Translation Pfaffian mVMC
against Exact Diagonalization on the 3x4 full-2D PBC torus (dim = 627,264)
at U/t = 8.0, N_e = (5, 5), t'/t in {0.0, -0.2}.
"""

import json
import time
import numpy as np

from lattice import Lattice
from meanfield import build_bdg_pairing_matrix
from pfaffian_vmc import PfaffianHubbardVMC


def build_all_2d_translations(lat: Lattice):
    perms = []
    for dx in range(lat.lx):
        for dy in range(lat.ly):
            p = np.empty(lat.n_sites, dtype=np.int64)
            for i in range(lat.n_sites):
                x, y = int(lat.coords[i, 0]), int(lat.coords[i, 1])
                p[i] = lat.site((x + dx) % lat.lx, (y + dy) % lat.ly)
            perms.append((p, 1.0))
    return perms


def run():
    with open("checkpoints/ed_ground_truth.json") as f:
        ed_gt = json.load(f)

    lat = Lattice(4, 3, bc_x="PBC", bc_y="PBC")
    perms_2d = build_all_2d_translations(lat)
    results = {}

    for key, tp in [("3x4_pbc_n0833_tp0", 0.0), ("3x4_pbc_n0833_tp-2", -0.2)]:
        E_ex = ed_gt[key]["E_per_site"]
        print(f"\n{'='*76}")
        print(f"3x4 PBC SU(2) S=0 + Full 2D Trans (G=36) | tp={tp} | E_exact/N = {E_ex:.8f}")
        print(f"{'='*76}", flush=True)

        vmc = PfaffianHubbardVMC(
            lat, 5, 5, t=1.0, tp=tp, U=8.0, n_beta=3,
            spatial_perms=perms_2d,
            use_jastrow=True, use_spin_jastrow=False, use_dh=True, opt_F=True,
            seed=42
        )
        # Warm-start from saved Z2+2D-trans checkpoint if available
        ckpt_prev = f"checkpoints/vmc_{key}.npz"
        try:
            vmc.load_checkpoint(ckpt_prev)
            print(f"  Loaded warm-start from {ckpt_prev}", flush=True)
        except Exception:
            F0 = build_bdg_pairing_matrix(lat, 5, 5, t=1.0, tp_eff=tp, delta_d=0.25, m_afm=0.30, mu_shift=-0.2)
            vmc.set_F(F0)

        t0 = time.perf_counter()
        vmc.optimize(
            n_steps=80, n_chains=16, n_samples_per_chain=100,
            lr_start=0.08, lr_end=0.02, diag_start=2e-2, diag_end=2e-3,
            max_fs_norm=0.08, print_every=20, avg_last=15
        )
        obs = vmc.measure_observables(n_chains=16, n_samples_per_chain=250, burn_in_sweeps=15)
        lres = vmc.compute_lanczos_1step(n_chains=16, n_samples_per_chain=120, burn_in_sweeps=12)

        rel_err = 100.0 * (obs["E_per_site"] - E_ex) / abs(E_ex)
        rel_err_l1 = 100.0 * (lres["E_L1_per_site"] - E_ex) / abs(E_ex)
        print(f"  [SU(2) Bare] E/N    = {obs['E_per_site']:.6f} +/- {obs['E_per_site_err']:.6f} (rel err {rel_err:+.3f}%)")
        print(f"               <D>/N  = {obs['double_occ']:.5f} (ED {ed_gt[key]['double_occ']:.5f}) | <S^2> = {obs['S_total_sq']:.5f} +/- {obs['S_total_sq_err']:.5f}")
        print(f"               Pd(2)  = {obs['P_d_by_r']['2.0']:.5f} +/- {obs['P_d_err_by_r']['2.0']:.5f} (ED {ed_gt[key]['P_d_by_r']['2.0']:.5f})")
        print(f"  [SU(2) L1]   E_L1/N = {lres['E_L1_per_site']:.6f} +/- {lres['E_L1_err']:.6f} (rel err {rel_err_l1:+.3f}%) | var1/N = {lres['var1_per_site']:.4f}")
        print(f"               Total time = {time.perf_counter()-t0:.1f}s", flush=True)

        vmc.save_checkpoint(f"checkpoints/pf_vmc_{key}_su2.npz")
        results[key] = {
            "E_exact": E_ex,
            "n_params": vmc.n_params,
            "G": vmc.n_sym,
            "rel_err_pct": rel_err,
            "rel_err_l1_pct": rel_err_l1,
            "obs": obs,
            "lanczos_1step": lres,
        }

    with open("checkpoints/validation_3x4_su2.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved checkpoints/validation_3x4_su2.json")


if __name__ == "__main__":
    run()
