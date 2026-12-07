"""
Step 3A: Large-Scale Variational Optimization & Phase Exploration on the 4x8 PBC Torus
(N = 32 sites, N_up = 14, N_dn = 14, exact hole doping delta = 1/8, n = 0.875,
 Hilbert space dim = 2.22 x 10^17).

For both t'/t = 0.0 and t'/t = -0.2 at U/t = 8.0:
  1. Competing-Phase Basin Scan (all using identical mVMC + Z2 ansatz, 1077 params):
       - Basin 1: Uniform d-wave BCS
       - Basin 2: Period-4 half-filled vertical stripe + in-phase d-wave SC
       - Basin 3: Period-4 vertical stripe + anti-phase (PDW) d-wave SC
       - Basin 4: Period-8 filled stripe / AFM-SDW
  2. Iterative Ansatz Escalation Ladder (pushing E/N as low as possible):
       - H1: Fixed BdG d-wave BCS + Gutzwiller + Density Jastrow (baseline)
       - H2: Full variational mVMC (AGP + G + J + Js + DH + Z2 spin-flip, G=2, 1077p)
       - H3: mVMC + Spin-Symmetric RBM Neural Correlator (M=16, G=2, 2117p, CG-SR)
       - H4: mVMC + Spatial Symmetry Projection (4 y-trans x 2 x-refl x Z2, G=16, 1077p)
  3. High-precision measurements (32,000 samples across 16 chains) of:
       - E/N +/- err, E_kin/N, E_pot/N, <D>/N, <S^2>
       - Full 2D spin structure factor S(q) and charge structure factor N(q)
       - d-wave pairing P_d(r), Phi_yy(r), Phi_xx(r), Phi_xy(r), and Phi_yy(dx)
"""

import json
import os
import time
import numpy as np

from lattice import Lattice
from meanfield import build_bdg_pairing_matrix
from vmc import HubbardVMC


def build_pbc_4x8_sym_perms(lat: Lattice):
    """
    Build 8 spatial permutations on 4x8 PBC torus:
      4 y-translations (ty = 0,1,2,3) x 2 x-reflections (rx = +1, -1).
    Combined with Z2 spin-flip projection -> G = 16 exact symmetry branches
    (projects onto k_y = 0, x-inversion parity +1, S = even).
    """
    perms = []
    for ty in range(lat.ly):
        for rx in (1, -1):
            p = np.zeros(lat.n_sites, dtype=np.int64)
            for i in range(lat.n_sites):
                x, y = int(lat.coords[i, 0]), int(lat.coords[i, 1])
                nx = x if rx == 1 else (lat.lx - 1 - x)
                ny = (y + ty) % lat.ly
                p[i] = lat.site(nx, ny)
            perms.append(p)
    return perms


def serialize_obs(obs: dict) -> dict:
    """Convert numpy arrays in observable dict to JSON-serializable lists."""
    out = {}
    for k, v in obs.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, dict):
            out[k] = {str(dk): float(dv) for dk, dv in v.items()}
        elif isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def print_physics_summary(tag: str, obs: dict):
    S_q = obs["S_q"]
    S_q_err = obs["S_q_err"]
    N_q = obs["N_q"]
    N_q_err = obs["N_q_err"]
    qx = obs["qx"]
    qy = obs["qy"]

    sq_idx = np.unravel_index(np.argmax(S_q), S_q.shape)
    nq_no0 = N_q.copy()
    nq_no0[0, 0] = -1.0
    nq_idx = np.unravel_index(np.argmax(nq_no0), nq_no0.shape)

    print(f"\n  [{tag}] High-Precision Observables ({obs['n_samples_total']:,} samples, {obs['elapsed']:.1f}s):", flush=True)
    print(f"    E/N       = {obs['E_per_site']:.6f} +/- {obs['E_per_site_err']:.6f}  "
          f"(E_kin/N={obs['E_kin_per_site']:.5f}, E_pot/N={obs['E_pot_per_site']:.5f}, var/N={obs['E_var_per_site']:.4f})", flush=True)
    print(f"    <D>/N     = {obs['double_occ']:.5f} +/- {obs['double_occ_err']:.5f}  |  <S^2> = {obs['S_total_sq']:.4f}", flush=True)
    print(f"    Peak S(q) = {S_q[sq_idx]:.4f} +/- {S_q_err[sq_idx]:.4f} at q=({qx[sq_idx[0]]/np.pi:.2f}pi, {qy[sq_idx[1]]/np.pi:.2f}pi) "
          f"| S(pi,pi) = {S_q[4, 2]:.4f} +/- {S_q_err[4, 2]:.4f}", flush=True)
    print(f"    S(3pi/4,pi) = {S_q[3, 2]:.4f} +/- {S_q_err[3, 2]:.4f}  |  S(pi/2,pi) = {S_q[2, 2]:.4f} +/- {S_q_err[2, 2]:.4f}", flush=True)
    print(f"    Peak N(q!=0) = {nq_no0[nq_idx]:.4f} +/- {N_q_err[nq_idx]:.4f} at q=({qx[nq_idx[0]]/np.pi:.2f}pi, {qy[nq_idx[1]]/np.pi:.2f}pi) "
          f"| N(pi/2,0)={N_q[2, 0]:.4f}, N(pi/4,0)={N_q[1, 0]:.4f}", flush=True)
    hp = " ".join(f"{v:.3f}" for v in obs["hole_profile_x"])
    print(f"    Hole density n_h(x): [{hp}]", flush=True)
    pdr = ", ".join(f"r={r:.2f}:{obs['P_d_by_r'][r]:+.4f}({obs['P_d_err_by_r'][r]:.4f})"
                    for r in sorted(obs["P_d_by_r"].keys()) if r in (0.0, 1.0, 2.0, 3.0, 4.0) or r > 3.5)
    print(f"    P_d(r):      {pdr}", flush=True)
    pyy = ", ".join(f"dx={dx}:{obs['Phi_yy_dx'][dx]:+.5f}({obs['Phi_yy_dx_err'][dx]:.5f})"
                    for dx in sorted(obs["Phi_yy_dx"].keys()))
    print(f"    Phi_yy(dx):  {pyy}", flush=True)
    pxy = ", ".join(f"r={r:.2f}:{obs['Phi_xy_by_r'][r]:+.5f}"
                    for r in sorted(obs["Phi_xy_by_r"].keys())[:7])
    print(f"    Phi_xy(r):   {pxy}", flush=True)


def run_pbc_4x8():
    os.makedirs("checkpoints", exist_ok=True)
    lat = Lattice(8, 4, bc_x="PBC", bc_y="PBC")
    sym_perms_8 = build_pbc_4x8_sym_perms(lat)

    print("=" * 86)
    print(f"STEP 3A: 4x8 PBC TORUS PHASE EXPLORATION & ANSATZ OPTIMIZATION")
    print(f"         Lattice={lat}, N_e=(14,14), n=0.875 (delta=1/8), U/t=8.0")
    print("=" * 86, flush=True)

    all_results = {}

    for tp in [0.0, -0.2]:
        tp_tag = "tp0" if tp == 0.0 else "tp-02"
        print(f"\n{'#' * 86}")
        print(f"### 4x8 PBC TORUS | U/t = 8.0 | n = 0.875 | t'/t = {tp:+.1f}")
        print(f"{'#' * 86}", flush=True)

        tp_res = {"tp": tp, "lattice": "4x8_PBC", "n_up": 14, "n_dn": 14, "U": 8.0}

        # ---------------------------------------------------------------------
        # H1: Baseline Mean-Field d-wave BCS + Gutzwiller + Density Jastrow
        # ---------------------------------------------------------------------
        F_bcs = build_bdg_pairing_matrix(lat, 14, 14, tp_eff=tp, delta_d=0.25, m_afm=0.0, noise=1e-3, seed=10)
        vmc_h1 = HubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=False, use_dh=False,
            n_rbm_hidden=0, opt_F=False, spin_flip_proj=False,
            F_init=F_bcs, g_init=1.0, seed=10
        )
        print(f"\n--- [H1] Baseline: Fixed d-wave BCS + G + J ({vmc_h1.n_params} params) ---", flush=True)
        vmc_h1.optimize_sr(n_steps=45, n_chains=8, n_samples_per_chain=250,
                           lr=0.10, lr_end=0.02, verbose=True, log_every=15)
        e_h1, err_h1 = vmc_h1.quick_energy(n_chains=16, n_samples_per_chain=800)
        print(f"  => [H1] E/N = {e_h1:.6f} +/- {err_h1:.6f}", flush=True)
        tp_res["H1_baseline_bcs"] = {"n_params": vmc_h1.n_params, "E_per_site": e_h1, "E_err": err_h1}

        # ---------------------------------------------------------------------
        # Competing Phase Basin Scan with Full Variational mVMC + Z2 (G=2, 1077p)
        # ---------------------------------------------------------------------
        print(f"\n--- Competing Phase Basin Scan (mVMC AGP+G+J+Js+DH+Z2, G=2, 1077 params) ---", flush=True)
        basins = {
            "uniform_dwave": dict(tp_eff=tp, delta_d=0.25, m_afm=0.15, stripe_period=0, m_stripe=0.0, v_cdw=0.0, pdw_sign_flip=False),
            "stripe_p4_dwave": dict(tp_eff=tp, delta_d=0.18, m_afm=0.0, stripe_period=4, m_stripe=0.55, v_cdw=0.20, pdw_sign_flip=False),
            "stripe_p4_pdw": dict(tp_eff=tp, delta_d=0.20, m_afm=0.0, stripe_period=4, m_stripe=0.55, v_cdw=0.20, pdw_sign_flip=True),
            "stripe_p8_afm": dict(tp_eff=tp, delta_d=0.08, m_afm=0.0, stripe_period=8, m_stripe=0.60, v_cdw=0.25, pdw_sign_flip=False),
        }

        basin_models = {}
        basin_summary = {}
        for b_idx, (bname, bkwargs) in enumerate(basins.items()):
            F_init = build_bdg_pairing_matrix(lat, 14, 14, noise=0.02, seed=100 + b_idx, **bkwargs)
            vmc_b = HubbardVMC(
                lat, 14, 14, t=1.0, tp=tp, U=8.0,
                use_jastrow=True, use_spin_jastrow=True, use_dh=True,
                n_rbm_hidden=0, opt_F=True, spin_flip_proj=True, spin_flip_chi=1.0,
                F_init=F_init, g_init=1.1, seed=200 + b_idx
            )
            print(f"\n  >> Basin [{bname}] (80 SR steps, 2400 samples/step):", flush=True)
            vmc_b.optimize_sr(
                n_steps=80, n_chains=8, n_samples_per_chain=300,
                burn_in_sweeps=6, thin_factor=0.8, p_exchange=0.25,
                lr=0.10, lr_end=0.025, diag_shift=3e-2, diag_shift_end=3e-3,
                max_fs_step=0.12, verbose=True, log_every=20
            )
            e_b, err_b = vmc_b.quick_energy(n_chains=16, n_samples_per_chain=600)
            print(f"  => Basin [{bname}] E/N = {e_b:.6f} +/- {err_b:.6f}", flush=True)
            basin_models[bname] = vmc_b
            basin_summary[bname] = {"E_per_site": e_b, "E_err": err_b}

        tp_res["basin_scan"] = basin_summary
        winner_name = min(basin_summary, key=lambda k: basin_summary[k]["E_per_site"])
        print(f"\n  *** WINNING BASIN at t'={tp:+.1f}: {winner_name} "
              f"(E/N = {basin_summary[winner_name]['E_per_site']:.6f}) ***", flush=True)

        # ---------------------------------------------------------------------
        # H2: Extended Fine-Tuning of Winning mVMC + Z2 State (+100 SR steps)
        # ---------------------------------------------------------------------
        vmc_h2 = basin_models[winner_name]
        print(f"\n--- [H2] Deep SR Fine-Tuning of {winner_name} (mVMC+Z2, G=2, 1077p) ---", flush=True)
        vmc_h2.optimize_sr(
            n_steps=100, n_chains=8, n_samples_per_chain=350,
            burn_in_sweeps=4, thin_factor=0.9, p_exchange=0.25,
            lr=0.04, lr_end=0.008, diag_shift=8e-3, diag_shift_end=1e-3,
            max_fs_step=0.08, verbose=True, log_every=25
        )
        obs_h2 = vmc_h2.measure_observables(
            n_chains=16, n_samples_per_chain=1500, burn_in_sweeps=12,
            thin_factor=1.2, p_exchange=0.25, measure_pairing=True, measure_sxy=True, pair_stride=8
        )
        print_physics_summary(f"H2 mVMC+Z2 ({winner_name})", obs_h2)
        vmc_h2.save_checkpoint(f"checkpoints/vmc_4x8_pbc_{tp_tag}_H2_{winner_name}.npz",
                               metadata={"tp": tp, "stage": "H2", "basin": winner_name, "E_per_site": obs_h2["E_per_site"]})
        tp_res["H2_mvmc_Z2"] = {"winner_basin": winner_name, "n_params": vmc_h2.n_params, "G": 2,
                                "obs": serialize_obs(obs_h2)}

        # Also measure observables on the runner-up competing phase (e.g. uniform_dwave vs stripe)
        # so we can contrast stripe vs d-wave observables directly!
        contrast_name = "uniform_dwave" if winner_name != "uniform_dwave" else "stripe_p4_dwave"
        vmc_ct = basin_models[contrast_name]
        vmc_ct.optimize_sr(
            n_steps=40, n_chains=8, n_samples_per_chain=300,
            burn_in_sweeps=4, thin_factor=0.9, p_exchange=0.25,
            lr=0.03, lr_end=0.008, diag_shift=8e-3, diag_shift_end=2e-3,
            verbose=False
        )
        obs_ct = vmc_ct.measure_observables(
            n_chains=16, n_samples_per_chain=1000, burn_in_sweeps=10,
            thin_factor=1.2, p_exchange=0.25, measure_pairing=True, measure_sxy=True, pair_stride=8
        )
        print_physics_summary(f"Contrast Basin ({contrast_name})", obs_ct)
        tp_res["contrast_basin"] = {"name": contrast_name, "obs": serialize_obs(obs_ct)}

        # ---------------------------------------------------------------------
        # H3: mVMC + Z2 + Spin-Symmetric RBM Neural Correlator (M=16, 2117p)
        # ---------------------------------------------------------------------
        print(f"\n--- [H3] Neural Jastrow Upgrade: mVMC + Z2 + Spin-Sym RBM(M=16, G=2, 2117p) ---", flush=True)
        vmc_h3 = HubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=True, use_dh=True,
            n_rbm_hidden=16, rbm_spin_sym=True, opt_F=True,
            spin_flip_proj=True, spin_flip_chi=1.0,
            F_init=vmc_h2.F.copy(), g_init=vmc_h2.g_gutz, seed=300
        )
        vmc_h3.v_jastrow = vmc_h2.v_jastrow.copy()
        vmc_h3.vs_jastrow = vmc_h2.vs_jastrow.copy()
        vmc_h3.alpha_dh = vmc_h2.alpha_dh.copy()
        vmc_h3.optimize_sr(
            n_steps=60, n_chains=8, n_samples_per_chain=300,
            burn_in_sweeps=6, thin_factor=0.8, p_exchange=0.25,
            lr=0.04, lr_end=0.008, diag_shift=1.5e-2, diag_shift_end=2e-3,
            max_fs_step=0.08, l2_rbm=3e-4, verbose=True, log_every=15
        )
        obs_h3 = vmc_h3.measure_observables(
            n_chains=16, n_samples_per_chain=1200, burn_in_sweeps=10,
            thin_factor=1.1, p_exchange=0.25, measure_pairing=True, measure_sxy=True, pair_stride=8
        )
        print_physics_summary("H3 mVMC+Z2+RBM(16)", obs_h3)
        vmc_h3.save_checkpoint(f"checkpoints/vmc_4x8_pbc_{tp_tag}_H3_RBM16.npz",
                               metadata={"tp": tp, "stage": "H3", "E_per_site": obs_h3["E_per_site"]})
        tp_res["H3_mvmc_Z2_RBM16"] = {"n_params": vmc_h3.n_params, "G": 2, "obs": serialize_obs(obs_h3)}

        # ---------------------------------------------------------------------
        # H4: Quantum-Number Spatial Symmetry Projection (G=16: 4 y-trans x 2 x-refl x Z2)
        # ---------------------------------------------------------------------
        print(f"\n--- [H4] Symmetry Projection: mVMC + Z2 + (4 y-trans x 2 x-refl) (G=16, 1077p) ---", flush=True)
        vmc_h4 = HubbardVMC(
            lat, 14, 14, t=1.0, tp=tp, U=8.0,
            use_jastrow=True, use_spin_jastrow=True, use_dh=True,
            n_rbm_hidden=0, opt_F=True,
            spin_flip_proj=True, spin_flip_chi=1.0,
            spatial_perms=sym_perms_8,
            F_init=vmc_h2.F.copy(), g_init=vmc_h2.g_gutz, seed=400
        )
        vmc_h4.v_jastrow = vmc_h2.v_jastrow.copy()
        vmc_h4.vs_jastrow = vmc_h2.vs_jastrow.copy()
        vmc_h4.alpha_dh = vmc_h2.alpha_dh.copy()
        vmc_h4.optimize_sr(
            n_steps=50, n_chains=8, n_samples_per_chain=200,
            burn_in_sweeps=6, thin_factor=0.7, p_exchange=0.25,
            lr=0.04, lr_end=0.01, diag_shift=1.5e-2, diag_shift_end=2e-3,
            max_fs_step=0.08, verbose=True, log_every=10
        )
        obs_h4 = vmc_h4.measure_observables(
            n_chains=16, n_samples_per_chain=1000, burn_in_sweeps=10,
            thin_factor=1.0, p_exchange=0.25, measure_pairing=True, measure_sxy=True, pair_stride=10
        )
        print_physics_summary("H4 mVMC+Z2+SymProj(G=16)", obs_h4)
        vmc_h4.save_checkpoint(f"checkpoints/vmc_4x8_pbc_{tp_tag}_H4_SymProj16.npz",
                               metadata={"tp": tp, "stage": "H4", "G": 16, "E_per_site": obs_h4["E_per_site"]})
        tp_res["H4_mvmc_SymProj16"] = {"n_params": vmc_h4.n_params, "G": 16, "obs": serialize_obs(obs_h4)}

        all_results[tp_tag] = tp_res
        # Incremental save after each t' so partial results are always safe!
        with open("checkpoints/results_4x8_pbc.json", "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved checkpoints/results_4x8_pbc.json (completed {tp_tag})", flush=True)


if __name__ == "__main__":
    run_pbc_4x8()
