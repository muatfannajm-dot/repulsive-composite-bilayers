"""
Symmetry-Projected VMC Validation on the 2x4 (N=8, N_e=(4,3), exact delta=1/8) Cluster.

Tests momentum & reflection symmetry sectors (kx in {0, pi, +-pi/2}, Ry in {+1, -1})
to identify the exact ground-state irrep and push variational error strictly below 1%.
"""

import json
import numpy as np

from lattice import Lattice
from meanfield import build_bdg_pairing_matrix
from vmc import HubbardVMC


def tx_perm(m: int) -> np.ndarray:
    p = np.zeros(8, dtype=np.int64)
    for y in range(2):
        for x in range(4):
            p[y * 4 + x] = y * 4 + (x + m) % 4
    return p


def ry_perm(p_in: np.ndarray) -> np.ndarray:
    p = np.zeros(8, dtype=np.int64)
    for y in range(2):
        for x in range(4):
            p[y * 4 + x] = (1 - y) * 4 + (p_in[y * 4 + x] % 4)
    return p


def rx_perm(p_in: np.ndarray) -> np.ndarray:
    p = np.zeros(8, dtype=np.int64)
    for y in range(2):
        for x in range(4):
            val = p_in[y * 4 + x]
            p[y * 4 + x] = (val // 4) * 4 + (3 - (val % 4))
    return p


def run():
    with open("checkpoints/ed_ground_truth.json") as f:
        ed_data = json.load(f)

    lat = Lattice(4, 2, bc_x="PBC", bc_y="OBC")

    base_pi2_ryp = [tx_perm(0), tx_perm(2), ry_perm(tx_perm(0)), ry_perm(tx_perm(2))]
    c_pi2_ryp = [1.0, -1.0, 1.0, -1.0]

    sectors = {
        "kx=pi/2,Ry=+1,Rx=+1": (
            base_pi2_ryp + [rx_perm(p) for p in base_pi2_ryp],
            c_pi2_ryp + c_pi2_ryp,
        ),
        "kx=pi/2,Ry=+1,Rx=-1": (
            base_pi2_ryp + [rx_perm(p) for p in base_pi2_ryp],
            c_pi2_ryp + [-c for c in c_pi2_ryp],
        ),
        "kx=0,Ry=-1": (
            [tx_perm(m) for m in range(4)] + [ry_perm(tx_perm(m)) for m in range(4)],
            [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
        ),
        "kx=pi,Ry=+1": (
            [tx_perm(m) for m in range(4)] + [ry_perm(tx_perm(m)) for m in range(4)],
            [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        ),
    }

    out = {}
    for tp, key in [(0.0, "2x4_cyl_n0875_tp0"), (-0.2, "2x4_cyl_n0875_tp-2")]:
        E_ex = ed_data[key]["E_per_site"]
        print(f"\n=== {key} (E_exact/N = {E_ex:.8f}) ===", flush=True)
        best = (1e9, None, None)
        sector_results = {}
        for sname, (perms, chis) in sectors.items():
            F0 = build_bdg_pairing_matrix(lat, 4, 3, tp_eff=tp, delta_d=0.25, m_afm=0.3, noise=0.1, seed=42)
            vmc = HubbardVMC(
                lat, 4, 3, t=1.0, tp=tp, U=8.0,
                use_jastrow=True, use_spin_jastrow=True, use_dh=True,
                n_rbm_hidden=0, opt_F=True,
                spatial_perms=perms, spatial_chis=chis,
                F_init=F0, g_init=1.0, seed=7
            )
            vmc.optimize_sr(n_steps=80, n_chains=8, n_samples_per_chain=250,
                            lr=0.10, lr_end=0.015, verbose=False)
            e, err = vmc.quick_energy(n_chains=8, n_samples_per_chain=800)
            rerr = 100.0 * (e - E_ex) / abs(E_ex)
            print(f"  {sname:15s} (G={vmc.n_sym}): E/N = {e:.6f} +/- {err:.6f} (rel err = {rerr:+.3f}%)", flush=True)
            sector_results[sname] = {"E": e, "err": err, "rel_err_pct": rerr}
            if e < best[0]:
                best = (e, sname, vmc)

        _, bname, bvmc = best
        bvmc.optimize_sr(n_steps=80, n_chains=8, n_samples_per_chain=400,
                         lr=0.05, lr_end=0.008, diag_shift=1e-2, diag_shift_end=1e-3, verbose=False)
        obs = bvmc.measure_observables(n_chains=16, n_samples_per_chain=2500,
                                       measure_pairing=True, measure_sxy=True, pair_stride=4)
        rerr = 100.0 * (obs["E_per_site"] - E_ex) / abs(E_ex)
        print(f"  >>> BEST [{bname}]: E/N = {obs['E_per_site']:.6f} +/- {obs['E_per_site_err']:.6f} "
              f"(rel err = {rerr:+.3f}%)", flush=True)
        print(f"      <D>/N = {obs['double_occ']:.5f} +/- {obs['double_occ_err']:.5f} "
              f"(ED {ed_data[key]['double_occ']:.5f}) | <S^2> = {obs['S_total_sq']:.4f} (ED 0.7500)", flush=True)
        print(f"      P_d(r=0): {obs['P_d_by_r'][0.0]:.5f} +/- {obs['P_d_err_by_r'][0.0]:.5f} "
              f"(ED {ed_data[key]['P_d_by_r']['0.0']:.5f})", flush=True)
        print(f"      P_d(r=2): {obs['P_d_by_r'][2.0]:.5f} +/- {obs['P_d_err_by_r'][2.0]:.5f} "
              f"(ED {ed_data[key]['P_d_by_r']['2.0']:.5f})", flush=True)

        bvmc.save_checkpoint(
            f"checkpoints/vmc_{key}_symproj.npz",
            metadata={"sector": bname, "E_per_site": obs["E_per_site"], "E_exact": E_ex}
        )
        out[key] = {
            "E_exact": E_ex,
            "best_sector": bname,
            "G": bvmc.n_sym,
            "E": obs["E_per_site"],
            "err": obs["E_per_site_err"],
            "rel_err_pct": rerr,
            "double_occ": obs["double_occ"],
            "S_total_sq": obs["S_total_sq"],
            "P_d_by_r": obs["P_d_by_r"],
            "P_d_err_by_r": obs["P_d_err_by_r"],
            "sectors": sector_results,
        }

    with open("checkpoints/validation_2x4_symproj.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved 2x4 symmetry-projected validation to checkpoints/validation_2x4_symproj.json")


if __name__ == "__main__":
    run()
