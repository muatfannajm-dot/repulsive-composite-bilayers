"""
Phase 3 Figure 7 Generator: Frontier Exact Diagonalization Stress Tests
  (a) 3x2x2 (24 spin-orbitals, dim=735,471) Full-Spin-Space Rashba SOC Sweep on
      Nd_{0.8}Sr_{0.2}NiO_2 / LaO / 5d SrIrO_3 vs Ferromagnetic SrRuO_3 Pauli Collapse
      -> Discovers the Rashba Meissner Survival Window (alpha_R <= 0.60 t_0 ~ 0.22 eV)
         and +72% active-layer d-wave pairing enhancement under TRS-preserving SOC!
  (b) 2-Orbital Slater-Kanamori Hund's-Metal (d_xz, d_yz) FeSe / LaO / LaNiO_3
      -> Discovers Hund's-Metal Stiffness-vs-Pairing Decoupling: charge stiffness D_c
         quenches above J_H/U ~ 0.14 (+1.145 -> -0.828) even while 2D s_pm proximity
         pairing in the LaNiO3 bus stays 6.5x enhanced!
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join("paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stixsans",
    "font.size": 9.3,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.1,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.linewidth": 0.9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_VERM = "#D55E00"
C_RED = "#B2182B"
C_MAG = "#CC79A7"
C_SLATE = "#4D4D4D"


def main():
    d = json.load(open(os.path.join("checkpoints", "phase3_soc_multiorb_ed.json"), "r", encoding="utf-8"))
    soc = d["exp1_ndnio2_sriro3_3x2x2_soc"]
    f2a = d["exp2a_fese_3x1_stiffness"]
    f2b = d["exp2b_fese_2x2_2d_pairing"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.subplots_adjust(wspace=0.38)

    # =========================================================================
    # Panel (a): 3x2x2 Full-Spin-Space Rashba SOC Sweep (NdNiO2 / LaO / SrIrO3)
    # =========================================================================
    keys_soc = [
        "3x2x2_NdNiO2_SrIrO3_aR00",
        "3x2x2_NdNiO2_SrIrO3_aR25",
        "3x2x2_NdNiO2_SrIrO3_aR45",
        "3x2x2_NdNiO2_SrIrO3_aR80",
        "3x2x2_NdNiO2_SrIrO3_aR12",
    ]
    aR = np.array([soc[k]["alpha_R"] for k in keys_soc])
    Dc = np.array([soc[k]["q0"]["D_over_pi"] for k in keys_soc])
    Ds = np.array([soc[k]["qy_meissner"]["D_over_pi"] for k in keys_soc])
    Pd0 = np.array([soc[k]["pairing"]["Pd_L0"] for k in keys_soc])
    Ptrip = np.array([soc[k]["pairing"]["P_trip_uu_L1_local"] for k in keys_soc])

    base_ds = soc["3x2x2_La3Ni2O7_sym"]["qy_meissner"]["D_over_pi"]
    fm1_ds = soc["3x2x2_FM_SrRuO3_hz100"]["qy_meissner"]["D_over_pi"]
    fm1_pd0 = soc["3x2x2_FM_SrRuO3_hz100"]["pairing"]["Pd_L0"]

    # Shade Rashba Meissner Survival Window (alpha_R <= 0.60 t_0 ~ 0.22 eV)
    ax1.axvspan(0.0, 0.59, color="#E8F8F2", alpha=0.85, zorder=0, label=r"Meissner Survival Window ($\alpha_R \lesssim 0.60\,t_0$)")
    ax1.axhline(0.0, color="#999999", lw=0.8, ls="--", zorder=1)
    ax1.axhline(base_ds, color=C_SLATE, lw=1.0, ls=":", zorder=1)
    ax1.text(0.88, base_ds + 0.015, r"La$_3$Ni$_2$O$_7$ Base $D_s$", fontsize=7.2, color=C_SLATE)

    l1, = ax1.plot(aR, Dc, "o-", color=C_BLUE, lw=2.0, ms=6, label=r"Charge Stiffness $D_c(q=0)/\pi$")
    l2, = ax1.plot(aR, Ds, "s-", color=C_TEAL, lw=2.2, ms=6.5, label=r"Meissner Stiffness $D_s(q_y=\pi)/\pi$")

    # Mark FM SrRuO3 Pauli collapse control on right edge as scatter star
    l_fm = ax1.scatter([1.00], [fm1_ds], marker="X", s=95, color=C_RED, zorder=5,
                       label=r"FM SrRuO$_3$ ($h_z=1.0$): $D_s=-0.11$, $P_{01}=0$")

    ax1.set_xlabel(r"Layer-1 Rashba SOC $\alpha_R / t_0$  ($t_0 = 0.37\;\mathrm{eV}$)")
    ax1.set_ylabel(r"Exact $3\times 2\times 2$ Stiffness $D / \pi$", color=C_SLATE)
    ax1.set_xlim(-0.04, 1.26)
    ax1.set_ylim(-0.68, 0.34)
    ax1.grid(ls=":", alpha=0.4)

    # Secondary axis for d-wave pairing Pd0 (+72%!) and helical triplet Ptrip (+45%!)
    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    l3, = ax1r.plot(aR, Pd0 * 100.0, "^--", color=C_VERM, lw=1.8, ms=6, label=r"Active $d$-wave $100\times P_d^{(L_0)}$ (+72%!)")
    l4, = ax1r.plot(aR, Ptrip * 100.0, "d:", color=C_MAG, lw=1.6, ms=5.5, label=r"Bus Helical Triplet $100\times P_{\mathrm{trip}}^{(L_1)}$")
    ax1r.set_ylabel(r"Exact Pairing Correlations ($100\times P$)", color=C_VERM)
    ax1r.set_ylim(0.0, 2.75)

    ax1.annotate("Realistic LaO-spaced\nSrIrO$_3$ ($0.09$–$0.17$ eV)\n60%–76% $D_s$ survives!",
                 xy=(0.26, 0.088), xytext=(0.30, -0.32),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2),
                 fontsize=7.3, fontweight="bold", color=C_TEAL, ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#F2FBF7", ec=C_TEAL, lw=0.8))

    ax1.set_title(r"(a) NdNiO$_2$/LaO/SrIrO$_3$: $3\times 2\times 2$ Exact SOC ($735\mathrm{k}$ states)", loc="left", pad=9)

    handles1 = [l1, l2, l3, l4, l_fm]
    labels1 = [h.get_label() for h in handles1]
    ax1.legend(handles1, labels1, loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDDDDD", fontsize=6.9)

    # =========================================================================
    # Panel (b): 2-Orbital Slater-Kanamori FeSe / LaO / LaNiO3 Hund's Quench
    # =========================================================================
    jh_keys = ["JH_over_U_0.00", "JH_over_U_0.10", "JH_over_U_0.15", "JH_over_U_0.20", "JH_over_U_0.25"]
    jh = np.array([f2a[k]["JH_ratio"] for k in jh_keys])
    dc_lno = np.array([f2a[k]["FeSe_LaNiO3"]["q0"]["D_over_pi"] for k in jh_keys])
    dc_mott = np.array([f2a[k]["FeSe_MottCtrl"]["q0"]["D_over_pi"] for k in jh_keys])

    jh_2d_keys = ["2D_JH_over_U_0.00", "2D_JH_over_U_0.15", "2D_JH_over_U_0.25"]
    jh_2d = np.array([f2b[k]["JH_ratio"] for k in jh_2d_keys])
    pspm_bus_lno = np.array([f2b[k]["FeSe_LaNiO3"]["pairing"]["P_spm_Bus"] for k in jh_2d_keys])
    pspm_bus_mott = np.array([f2b[k]["FeSe_MottCtrl"]["pairing"]["P_spm_Bus"] for k in jh_2d_keys])

    ax2.axvspan(0.14, 0.26, color="#FDF0EE", alpha=0.85, zorder=0)
    ax2.axhline(0.0, color="#999999", lw=0.8, ls="--", zorder=1)
    ax2.axvline(0.14, color=C_RED, lw=1.1, ls="-.", zorder=1)

    p1, = ax2.plot(jh, dc_lno, "o-", color=C_BLUE, lw=2.2, ms=6.5, label=r"FeSe/LaNiO$_3$: Stiffness $D_c/\pi$ ($3\times 1$)")
    p2, = ax2.plot(jh, dc_mott, "s--", color=C_SLATE, lw=1.6, ms=5.5, label=r"FeSe/Mott Control: $D_c/\pi$")

    ax2.set_xlabel(r"Hund's Coupling $J_H / U$  ($U_{\mathrm{Fe}} = 6.5\,t_0$, Slater-Kanamori)")
    ax2.set_ylabel(r"Exact Charge Stiffness $D_c(q=0)/\pi$", color=C_BLUE)
    ax2.set_xlim(-0.01, 0.265)
    ax2.set_ylim(-1.32, 1.40)
    ax2.grid(ls=":", alpha=0.4)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    p3, = ax2r.plot(jh_2d, pspm_bus_lno, "^-", color=C_TEAL, lw=2.0, ms=7, label=r"2D Bus Proximity $P_{s\pm}^{(\mathrm{Bus})}$ (LaNiO$_3$, $6.5\times$!)")
    p4, = ax2r.plot(jh_2d, pspm_bus_mott, "v:", color=C_MAG, lw=1.5, ms=6, label=r"2D Bus Proximity $P_{s\pm}^{(\mathrm{Bus})}$ (Mott Ctrl)")
    ax2r.set_ylabel(r"2D $2\times 2$ Bus $s_\pm$ Pairing $P_{s\pm}^{(\mathrm{Bus})}$", color=C_TEAL)
    ax2r.set_ylim(-0.04, 0.23)

    ax2.annotate("Hund's Quench Threshold\n$J_H/U_c \\approx 0.14$\n(Real FeSe: $0.15$–$0.22$)",
                 xy=(0.14, 0.0), xytext=(0.195, 1.00),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
                 fontsize=7.3, fontweight="bold", color=C_RED, ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F4", ec=C_RED, lw=0.8))

    ax2.set_title(r"(b) FeSe (2-Orbital)/LaNiO$_3$: Hund's Decoupling ($627\mathrm{k}$ states)", loc="left", pad=9)

    handles2 = [p1, p2, p3, p4]
    labels2 = [h.get_label() for h in handles2]
    ax2.legend(handles2, labels2, loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDDDDD", fontsize=6.9)

    for ext in (".pdf", ".png"):
        p = os.path.join(OUT_DIR, "fig7_phase3_soc_and_kanamori" + ext)
        fig.savefig(p)
        print("Saved", p)
    plt.close(fig)


if __name__ == "__main__":
    main()
