"""
Step 2 Validation: Verify Variational Principle (E_var >= E_exact) and <1% Relative Error
against Exact Diagonalization across 2x4 (exact delta=1/8 and n=0.75) and 3x4 PBC clusters.

Demonstrates systematic improvement across the ansatz hierarchy:
  (A) Gutzwiller + d-wave BCS (mean-field F, Jastrow only)
  (B) mVMC: Gutzwiller + Density/Spin Jastrow + Doublon-Holon + Full Variational AGP (F_ij)
  (C) mVMC + RBM Neural Correlator + Symmetry Projection (spin-flip Z2 + spatial symmetries)
"""

import json
import os
import time
import numpy as np

from lattice import Lattice
from meanfield import build_bdg_pairing_matrix
from vmc import HubbardVMC


def run_validation():
    with open("checkpoints/ed_ground_truth.json") as f:
        ed_data = json.load(f)

    print("=" * 84)
    print("STEP 2 VALIDATION: VMC+SR vs EXACT DIAGONALIZATION (TARGET: E_var >= E_exact, <1% err)")
    print("=" * 84)

    summary = {}

    # -------------------------------------------------------------------------
    # 1. Ablation ladder on 2x4 (exact delta=1/8, N_e=(4,3), t'=0.0 and t'=-0.2)
    # -------------------------------------------------------------------------
    for tp, key in [(0.0, "2x4_cyl_n0875_tp0"), (-0.2, "2x4_cyl_n0875_tp-2")]:
        lat = Lattice(4, 2, bc_x="PBC", bc_y="OBC")
        E_ex = ed_data[key]["E_per_site"]
        print(f"\n>>> Benchmark: {key} | E_exact/N = {E_ex:.8f} (N=8, N_e=(4,3), delta=1/8, t'={tp:+.1f})")

        # Stage A: Mean-field d-wave BCS + Gutzwiller + Jastrow (fixed F)
        F_bcs = build_bdg_pairing_matrix(lat, 4, 3, tp_eff=tp, delta_d=0.25, m_afm=0.2, noise=0.02, seed=42)
        vmc_a = HubbardVMC(
            lat, 4, 3, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=False, use_dh=False,
            n_rbm_hidden=0, opt_F=False, F_init=F_bcs, g_init=1.0, seed=101
        )
        vmc_a.optimize_sr(n_steps=60, n_chains=8, n_samples_per_chain=300,
                          lr=0.1, lr_end=0.02, verbose=False)
        obs_a = vmc_a.measure_observables(n_chains=16, n_samples_per_chain=2000,
                                          measure_pairing=False, measure_sxy=False)
        err_a = 100.0 * (obs_a["E_per_site"] - E_ex) / abs(E_ex)
        print(f"  [A] G+J+BdG(fixed F) ({vmc_a.n_params:3d}p): E/N = {obs_a['E_per_site']:.6f} +/- {obs_a['E_per_site_err']:.6f} "
              f"(rel err = {err_a:+.3f}%)")

        # Stage B: Full variational AGP + G + J + Js + DH (mVMC)
        vmc_b = HubbardVMC(
            lat, 4, 3, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=True, use_dh=True,
            n_rbm_hidden=0, opt_F=True, F_init=F_bcs, g_init=1.0, seed=102
        )
        vmc_b.optimize_sr(n_steps=140, n_chains=8, n_samples_per_chain=300,
                          lr=0.10, lr_end=0.015, diag_shift=2e-2, diag_shift_end=1e-3,
                          verbose=True, log_every=35)
        obs_b = vmc_b.measure_observables(n_chains=16, n_samples_per_chain=2000,
                                          measure_pairing=True, measure_sxy=True, pair_stride=4)
        err_b = 100.0 * (obs_b["E_per_site"] - E_ex) / abs(E_ex)
        print(f"  [B] mVMC AGP+G+J+Js+DH ({vmc_b.n_params:3d}p): E/N = {obs_b['E_per_site']:.6f} +/- {obs_b['E_per_site_err']:.6f} "
              f"(rel err = {err_b:+.3f}%)")

        # Stage C: mVMC + RBM (M=12)
        vmc_c1 = HubbardVMC(
            lat, 4, 3, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=True, use_dh=True,
            n_rbm_hidden=12, rbm_spin_sym=False, opt_F=True,
            F_init=vmc_b.F.copy(), g_init=vmc_b.g_gutz, seed=103
        )
        vmc_c1.v_jastrow = vmc_b.v_jastrow.copy()
        vmc_c1.vs_jastrow = vmc_b.vs_jastrow.copy()
        vmc_c1.alpha_dh = vmc_b.alpha_dh.copy()
        vmc_c1.optimize_sr(n_steps=140, n_chains=8, n_samples_per_chain=350,
                           lr=0.08, lr_end=0.012, diag_shift=2e-2, diag_shift_end=2e-3,
                           l2_rbm=2e-4, verbose=True, log_every=35)
        obs_c1 = vmc_c1.measure_observables(n_chains=16, n_samples_per_chain=2500,
                                            measure_pairing=True, measure_sxy=True, pair_stride=4)
        err_c1 = 100.0 * (obs_c1["E_per_site"] - E_ex) / abs(E_ex)
        print(f"  [C] mVMC+RBM(12) ({vmc_c1.n_params:3d}p): E/N = {obs_c1['E_per_site']:.6f} +/- {obs_c1['E_per_site_err']:.6f} "
              f"(rel err = {err_c1:+.3f}%)")
        print(f"      Variational check: E_var - E_ex = {obs_c1['E_per_site'] - E_ex:+.6f} "
              f"(>= -3*err? {obs_c1['E_per_site'] + 3*obs_c1['E_per_site_err'] >= E_ex})")
        print(f"      <D>/N: VMC={obs_c1['double_occ']:.5f}+/-{obs_c1['double_occ_err']:.5f} vs ED={ed_data[key]['double_occ']:.5f}")
        print(f"      P_d(r=0): VMC={obs_c1['P_d_by_r'][0.0]:.5f}+/-{obs_c1['P_d_err_by_r'][0.0]:.5f} "
              f"vs ED={ed_data[key]['P_d_by_r']['0.0']:.5f}")
        print(f"      P_d(r=2): VMC={obs_c1['P_d_by_r'][2.0]:.5f}+/-{obs_c1['P_d_err_by_r'][2.0]:.5f} "
              f"vs ED={ed_data[key]['P_d_by_r']['2.0']:.5f}")

        vmc_c1.save_checkpoint(f"checkpoints/vmc_{key}.npz", metadata={"E_per_site": obs_c1["E_per_site"], "E_exact": E_ex})
        summary[key] = {
            "E_exact": E_ex,
            "stage_A": {"E": obs_a["E_per_site"], "err": obs_a["E_per_site_err"], "rel_err_pct": err_a},
            "stage_B": {"E": obs_b["E_per_site"], "err": obs_b["E_per_site_err"], "rel_err_pct": err_b},
            "stage_C": {"E": obs_c1["E_per_site"], "err": obs_c1["E_per_site_err"], "rel_err_pct": err_c1,
                        "double_occ": obs_c1["double_occ"], "P_d_by_r": obs_c1["P_d_by_r"],
                        "P_d_err_by_r": obs_c1["P_d_err_by_r"]},
        }

    # -------------------------------------------------------------------------
    # 2. Full 2D PBC Torus 3x4 (N=12, N_e=(5,5), S_z=0, dim=627,264)
    #    Tests Spin-Flip Z2 + Spatial Symmetry Projection AND RBM!
    # -------------------------------------------------------------------------
    for tp, key in [(0.0, "3x4_pbc_n0833_tp0"), (-0.2, "3x4_pbc_n0833_tp-2")]:
        lat = Lattice(4, 3, bc_x="PBC", bc_y="PBC")
        E_ex = ed_data[key]["E_per_site"]
        print(f"\n>>> Benchmark: {key} | E_exact/N = {E_ex:.8f} (N=12, N_e=(5,5), full PBC, t'={tp:+.1f})")

        F0 = build_bdg_pairing_matrix(lat, 5, 5, tp_eff=tp, delta_d=0.30, m_afm=0.35, noise=0.03, seed=42)

        # Stage B: mVMC + Z2 spin-flip projection (G=2)
        vmc_m = HubbardVMC(
            lat, 5, 5, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=True, use_dh=True,
            n_rbm_hidden=0, opt_F=True,
            spin_flip_proj=True, spin_flip_chi=1.0,
            F_init=F0, g_init=1.0, seed=201
        )
        vmc_m.optimize_sr(n_steps=130, n_chains=8, n_samples_per_chain=350,
                          lr=0.10, lr_end=0.015, diag_shift=2e-2, diag_shift_end=1e-3,
                          verbose=True, log_every=35)
        obs_m = vmc_m.measure_observables(n_chains=16, n_samples_per_chain=1500,
                                          measure_pairing=True, measure_sxy=True, pair_stride=5)
        err_m = 100.0 * (obs_m["E_per_site"] - E_ex) / abs(E_ex)
        print(f"  [B] mVMC+Z2 ({vmc_m.n_params:3d}p, G=2): E/N = {obs_m['E_per_site']:.6f} +/- {obs_m['E_per_site_err']:.6f} "
              f"(rel err = {err_m:+.3f}%)")

        # Stage C1: mVMC + Z2 + Spin-Symmetric RBM (M=12)
        vmc_r = HubbardVMC(
            lat, 5, 5, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=True, use_dh=True,
            n_rbm_hidden=12, rbm_spin_sym=True, opt_F=True,
            spin_flip_proj=True, spin_flip_chi=1.0,
            F_init=vmc_m.F.copy(), g_init=vmc_m.g_gutz, seed=202
        )
        vmc_r.v_jastrow = vmc_m.v_jastrow.copy()
        vmc_r.vs_jastrow = vmc_m.vs_jastrow.copy()
        vmc_r.alpha_dh = vmc_m.alpha_dh.copy()
        vmc_r.optimize_sr(n_steps=130, n_chains=8, n_samples_per_chain=350,
                          lr=0.08, lr_end=0.012, diag_shift=2e-2, diag_shift_end=2e-3,
                          l2_rbm=2e-4, verbose=True, log_every=35)
        obs_r = vmc_r.measure_observables(n_chains=16, n_samples_per_chain=2000,
                                          measure_pairing=True, measure_sxy=True, pair_stride=5)
        err_r = 100.0 * (obs_r["E_per_site"] - E_ex) / abs(E_ex)
        print(f"  [C1] mVMC+Z2+RBM(12) ({vmc_r.n_params:3d}p, G=2): E/N = {obs_r['E_per_site']:.6f} +/- {obs_r['E_per_site_err']:.6f} "
              f"(rel err = {err_r:+.3f}%)")

        # Stage C2: mVMC + Z2 + Full Lattice Translation Projection (G = 12 * 2 = 24, exact k=(0,0), S=even!)
        perms_tr = lat.get_symmetry_permutations(include_translations_x=True,
                                                 include_translations_y=True,
                                                 include_reflections=False)
        vmc_sym = HubbardVMC(
            lat, 5, 5, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=True, use_dh=True,
            n_rbm_hidden=0, opt_F=True,
            spin_flip_proj=True, spin_flip_chi=1.0,
            spatial_perms=perms_tr,
            F_init=vmc_m.F.copy(), g_init=vmc_m.g_gutz, seed=203
        )
        vmc_sym.v_jastrow = vmc_m.v_jastrow.copy()
        vmc_sym.vs_jastrow = vmc_m.vs_jastrow.copy()
        vmc_sym.alpha_dh = vmc_m.alpha_dh.copy()
        vmc_sym.optimize_sr(n_steps=80, n_chains=8, n_samples_per_chain=250,
                            lr=0.08, lr_end=0.015, diag_shift=2e-2, diag_shift_end=2e-3,
                            verbose=True, log_every=20)
        obs_s = vmc_sym.measure_observables(n_chains=16, n_samples_per_chain=1200,
                                            measure_pairing=True, measure_sxy=True, pair_stride=6)
        err_s = 100.0 * (obs_s["E_per_site"] - E_ex) / abs(E_ex)
        print(f"  [C2] mVMC+Z2+TransProj ({vmc_sym.n_params:3d}p, G={vmc_sym.n_sym}): "
              f"E/N = {obs_s['E_per_site']:.6f} +/- {obs_s['E_per_site_err']:.6f} (rel err = {err_s:+.3f}%)")
        print(f"       <D>/N: VMC={obs_s['double_occ']:.5f}+/-{obs_s['double_occ_err']:.5f} vs ED={ed_data[key]['double_occ']:.5f}")
        print(f"       <S^2>: VMC={obs_s['S_total_sq']:.4f} vs ED={ed_data[key]['S_total_sq']:.4f}")
        for r_key in ["0.0", "1.0", "2.0"]:
            rk = float(r_key)
            print(f"       P_d(r={rk:.1f}): VMC={obs_s['P_d_by_r'][rk]:.5f}+/-{obs_s['P_d_err_by_r'][rk]:.5f} "
                  f"vs ED={ed_data[key]['P_d_by_r'][r_key]:.5f}")

        best_vmc = vmc_sym if obs_s["E_per_site"] < obs_r["E_per_site"] else vmc_r
        best_obs = obs_s if obs_s["E_per_site"] < obs_r["E_per_site"] else obs_r
        best_vmc.save_checkpoint(f"checkpoints/vmc_{key}.npz",
                                 metadata={"E_per_site": best_obs["E_per_site"], "E_exact": E_ex})

        summary[key] = {
            "E_exact": E_ex,
            "stage_B_mvmc_Z2": {"E": obs_m["E_per_site"], "err": obs_m["E_per_site_err"], "rel_err_pct": err_m},
            "stage_C1_RBM": {"E": obs_r["E_per_site"], "err": obs_r["E_per_site_err"], "rel_err_pct": err_r},
            "stage_C2_SymProj": {"E": obs_s["E_per_site"], "err": obs_s["E_per_site_err"], "rel_err_pct": err_s,
                                 "double_occ": obs_s["double_occ"], "S_total_sq": obs_s["S_total_sq"],
                                 "P_d_by_r": obs_s["P_d_by_r"], "P_d_err_by_r": obs_s["P_d_err_by_r"]},
        }

    with open("checkpoints/validation_ed_vs_vmc.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved Step 2 validation summary to checkpoints/validation_ed_vs_vmc.json")


if __name__ == "__main__":
    run_validation()
