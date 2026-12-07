"""
60-second high-statistics polish (n_samp_kubo=75, rcond=2e-2) for the 3 48-site points
that had a near-singular 4x4 jackknife fold, plus full verbatim table readout of
1ch, 2ch, and 4ch Kubo-backflow stiffness across ALL 32-site and 48-site architectures!
"""
import json
import math
import os
import time

from stiffness_vmc import BilayerLatticeVMC
from complex_pfaffian_vmc import (
    ComplexPfaffianVMC,
    make_heterobilayer_2sub_tying,
    init_complex_bilayer_F,
)
from kubo_4ch_vmc import measure_4ch_kubo_stiffness

PATH = os.path.join("checkpoints", "kubo_4ch_32_48.json")
with open(PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

lat48 = BilayerLatticeVMC(6, 4, bc_x="PBC", bc_y="PBC")
tmap, tsign, _ = make_heterobilayer_2sub_tying(lat48, allow_y_stripe=False)

targets = [
    ("48site_Control0_RungInsulator", 21, 1401),
    ("48site_BilayerSynergy",         21, 1402),
    ("48site_Kivelson_tp0.75",        21, 1403),
    ("48site_Kivelson_PureU8_U0",     21, 1404),
]

for label, np_e, seed in targets:
    old = data["site48_6x4x2"][label]
    t_l = tuple(old["t_layers"])
    tp_l = tuple(old["tp_layers"])
    U_l = tuple(old["U_layers"])
    V_l = tuple(old["V_layers"])
    eps1 = float(old["eps1"])
    tperp = float(old["t_perp"])
    t0 = time.perf_counter()
    print(f"\n>>> Polishing [{label}] (n_samp=75, rcond=2e-2)...", flush=True)
    vmc = ComplexPfaffianVMC(
        lat48, np_e, np_e, t_layers=t_l, tp_layers=tp_l, U_layers=U_l, V_layers=V_l,
        eps_layers=(0.0, eps1), t_perp=tperp, peierls_A0=0.0,
        n_beta=3, use_jastrow=True, opt_imag_F=False,
        F_tying_map=tmap, F_tying_sign=tsign, seed=seed,
    )
    vmc.set_F(init_complex_bilayer_F(
        lat48, np_e, vmc.T_complex, vmc.eps_site,
        delta_rung=0.55 if tperp >= 2.5 else (0.35 if tperp >= 0.5 else 0.15),
        delta_d0=0.28, delta_d1=0.16 if U_l[1] < 2 else 0.28,
        m_afm0=0.32, m_afm1=0.05 if U_l[1] < 2 else 0.32, seed=seed,
    ).real)
    vmc.optimize(
        n_steps=55, n_chains=8, n_samples_per_chain=95, burn_in_sweeps=4,
        lr_start=0.07, lr_end=0.008, diag_start=4e-2, diag_end=1.2e-2,
        max_fs_norm=0.05, print_every=0, avg_last=5,
    )
    obs = vmc.measure_observables(n_chains=12, n_samples_per_chain=120, burn_in_sweeps=8, compute_pairing=False)
    res_q0 = measure_4ch_kubo_stiffness(
        vmc, alpha="x", q=(0.0, 0.0, 0.0), mode="cos",
        n_chains=16, n_samples_per_chain=75, burn_in_sweeps=8, rcond=2e-2,
    )
    res_qy = measure_4ch_kubo_stiffness(
        vmc, alpha="x", q=(0.0, 2.0 * math.pi / 4.0, 0.0), mode="cos",
        n_chains=16, n_samples_per_chain=75, burn_in_sweeps=8, rcond=2e-2,
    )
    old.update({
        "E0_per_site": obs["E_per_site"], "E0_per_site_err": obs["E_per_site_err"],
        "E0_var_per_site": obs["E_var_per_site"],
        "n_L0": obs["n_L0"], "n_L1": obs["n_L1"],
        "docc_L0": obs["docc_L0"], "docc_L1": obs["docc_L1"],
        "rung_S_dot_S": obs["rung_S_dot_S"],
        "q0": res_q0, "qy_meissner": res_qy, "elapsed_s": time.perf_counter() - t0,
    })
    print(f"  q=0 : K={res_q0['K_dia']:.4f} | 2ch={res_q0['Ds_2ch']:+.4f}+/-{res_q0['Ds_2ch_err']:.4f} | "
          f"4ch={res_q0['Ds_4ch']:+.4f}+/-{res_q0['Ds_4ch_err']:.4f} (L0={res_q0['Ds_4ch_L0']:+.4f}, L1={res_q0['Ds_4ch_L1']:+.4f})", flush=True)
    print(f"  q_y : K={res_qy['K_dia']:.4f} | 2ch={res_qy['Ds_2ch']:+.4f}+/-{res_qy['Ds_2ch_err']:.4f} | "
          f"4ch={res_qy['Ds_4ch']:+.4f}+/-{res_qy['Ds_4ch_err']:.4f} (L0={res_qy['Ds_4ch_L0']:+.4f}, L1={res_qy['Ds_4ch_L1']:+.4f}) [{old['elapsed_s']:.1f}s]", flush=True)
    data["site48_6x4x2"][label] = old
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

print("\n=== FINAL VERBATIM SUMMARY: 32-SITE (4x4x2) ===", flush=True)
for k, r in data["site32_4x4x2"].items():
    q0, qy = r["q0"], r["qy_meissner"]
    print(f"  {k:32s} | q=0: K={q0['K_dia']:.3f} 2ch={q0['Ds_2ch']:+.4f}+/-{q0['Ds_2ch_err']:.4f} 4ch={q0['Ds_4ch']:+.4f}+/-{q0['Ds_4ch_err']:.4f} "
          f"| q_y: 2ch={qy['Ds_2ch']:+.4f}+/-{qy['Ds_2ch_err']:.4f} 4ch={qy['Ds_4ch']:+.4f}+/-{qy['Ds_4ch_err']:.4f}", flush=True)

print("\n=== FINAL VERBATIM SUMMARY: 48-SITE (6x4x2, delta=1/8) ===", flush=True)
for k, r in data["site48_6x4x2"].items():
    q0, qy = r["q0"], r["qy_meissner"]
    print(f"  {k:36s} | q=0: K={q0['K_dia']:.3f} 2ch={q0['Ds_2ch']:+.4f}+/-{q0['Ds_2ch_err']:.4f} 4ch={q0['Ds_4ch']:+.4f}+/-{q0['Ds_4ch_err']:.4f} "
          f"| q_y: 2ch={qy['Ds_2ch']:+.4f}+/-{qy['Ds_2ch_err']:.4f} 4ch={qy['Ds_4ch']:+.4f}+/-{qy['Ds_4ch_err']:.4f}", flush=True)
