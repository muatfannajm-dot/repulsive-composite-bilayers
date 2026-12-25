# Phase 3 (Version 4.0): Exact Full-Spin-Space `SOC` & Multi-Orbital Slater-Kanamori Stress Tests

**Author**: Mustafa Najm (Independent Researcher)  
**AI Assistance Disclosure**: Developed with computational and research assistance from **Neon** (Antigravity AI assistant, Google DeepMind).  
**Engines & Checkpoint**: [`hubbard_vmc/soc_multiorb_ed.py`](hubbard_vmc/soc_multiorb_ed.py) (exact `8.88e-16` Kanamori multiplet, `6.40e-17` SOC Hermiticity, `10^-11` Ward identity) & [`hubbard_vmc/run_phase3_soc_multiorb_ed.py`](hubbard_vmc/run_phase3_soc_multiorb_ed.py) $\to$ [`checkpoints/phase3_soc_multiorb_ed.json`](checkpoints/phase3_soc_multiorb_ed.json) (`16/16` exact points).

---

## Motivation: Stress-Testing Our Own Phase 2 Caveats

In Phase 2 (`v3.0.0`), single-band `SU(2)` Pfaffian mVMC identified two striking non-cuprate `48`-site winners alongside `Bi-2212 / LaO / LaNiO3`:
1. **`Nd0.8Sr0.2NiO2 / LaO / 5d SrIrO3`** (`0.13%` lattice mismatch, `105.5 meV` Meissner stiffness) — subject to the strong `5d` spin-orbit coupling ($\zeta \approx 0.45\text{ eV}$) of `SrIrO3`.
2. **`FeSe (1 u.c.) / LaO / LaNiO3`** (`333.5 meV` charge stiffness, `108%` proximity) — subject to the multi-orbital $t_{2g}$ Hund's-metal physics ($J_H / U \approx 0.15\text{--}0.22$) of `FeSe`.

Rather than leaving those caveats untested, we built two exact diagonalization (`ED`) engines with zero variational or `SU(2)` approximations (`735,471`-state full-spin-space Rashba `SOC` + `627,264`-state rotationally invariant 2-orbital Slater-Kanamori `U, U'=U-2J_H, J_H, J'=J_H`) to falsify or confirm each mechanism directly.

---

## Discovery 1: Exact Rashba `SOC` Meissner Window & `+72%` Pairing Boost in `Nd0.8Sr0.2NiO2 / LaO / SrIrO3`

On a closed-shell `3×2×2` (`12` sites = `24` spin-orbitals, `PBCx/PBCy`, `N_e = 8`, `dim = 735,471`) bilayer with balanced active-layer filling ($n_{L_0} \approx 0.80\text{--}0.85$), we swept Layer-1 TRS-preserving Rashba SOC $\alpha_R / t_0 \in [0.00, 1.20]$ ($t_0 = 0.37\text{ eV}$, up to the full `0.45 eV` atomic Ir-`5d` scale) and contrasted it directly against a **TRS-breaking ferromagnetic Zeeman control (`SrRuO3`, $h_z = 0.50, 1.00$)** and the symmetric **`La3Ni2O7` baseline**:

| `3×2×2` Exact ED (`735,471` states) | $\alpha_R / t_0$ | $h_z^{(L_1)}$ | $\langle S_z^2 \rangle$ | $K_{\text{dia}}$ | $D_c(q=0)/\pi$ | $D_s(q_y=\pi)/\pi$ | $P_d^{(L_0)}$ | $P_d^{(L_1)}$ | $P_d^{(L_{01})}$ | $P_{\text{trip},\uparrow\uparrow}^{(L_1)}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline*: `La3Ni2O7_sym` | `0.00` | `0.00` | `0.00` | `0.474` | `+0.4520` | `-0.0400` | `0.0087` | `0.0087` | `+0.0079` | `0.0429` |
| `NdNiO2 / LaO / SrIrO3` (`SU(2)`) | `0.00` | `0.00` | `0.00` | `0.334` | `+0.2440` | **`+0.1253`** | `0.0123` | `-0.0021` | `+0.0076` | `0.0128` |
| **`NdNiO2 / LaO / SrIrO3`** (`~0.09 eV`) | `0.25` | `0.00` | `0.12` | `0.369` | **`+0.2239`** | **`+0.0959` (`76.5%`)** | `0.0125` | `-0.0011` | **`+0.0080`** | `0.0168` (`+31%`) |
| **`NdNiO2 / LaO / SrIrO3`** (`~0.17 eV`) | `0.45` | `0.00` | `0.23` | `0.420` | **`+0.2035`** | **`+0.0749` (`59.8%`)** | **`0.0162` (`+32%`)** | `0.0000` | `+0.0071` | `0.0155` |
| `NdNiO2 / LaO / SrIrO3` (`~0.30 eV`) | `0.80` | `0.00` | `0.37` | `0.502` | `+0.1459` | `-0.1078` | **`0.0193` (`+57%`)** | **`+0.0020`** | `+0.0062` | `0.0171` |
| `NdNiO2 / LaO / SrIrO3` (`~0.45 eV`) | `1.20` | `0.00` | `0.46` | `0.583` | `+0.0745` | `-0.5406` | **`0.0212` (`+72%`)** | **`+0.0038`** | `+0.0056` | **`0.0186` (`+45%`)** |
| *FM Control*: `SrRuO3` (`hz = 0.50`) | `0.00` | `0.50` | `0.00` | `0.334` | `+0.2356` | `+0.1166` | `0.0116` | `-0.0026` | `+0.0064` | `0.0251` |
| *FM Control*: `SrRuO3` (`hz = 1.00`) | `0.00` | `1.00` | **`1.00`** | `0.335` | `+0.2828` | **`-0.1062`** | **`-0.0123` (Killed)** | `-0.0012` | **`0.0000` (Killed)** | `0.1073` |

### Key Physical Takeaways:
1. **TRS-Preserving `SOC` vs. Ferromagnetic Pair-Breaking**: Ferromagnetic exchange (`hz = 1.00`, crossing the Clogston–Chandrasekhar Pauli limit into $S_z = 1$) **completely annihilates** singlet pairing (`P_d^(L0) = -0.0123`, `P_d^(L01) = 0.0000`) and Meissner stiffness (`-0.1062`). By sharp contrast, strong TRS-preserving Rashba `SOC` in `SrIrO3` **never kills singlet pairs** — it monotonically **enhances** active-layer $d$-wave pairing by up to **`+72%`** (`0.0123 -> 0.0212`), flips `P_d^(L1)` positive (`-0.0021 -> +0.0038`), preserves positive cross-layer phase locking (`P_d^(L01) > 0`), and converts part of the proximity condensate into **helical $p$-wave equal-spin triplet pairing** (`+45%`).
2. **Quantitative Interfacial Rashba Window ($\alpha_R^* \approx 0.60\,t_0 \approx 0.22\text{ eV}$)**: Transverse Meissner stiffness $D_s(q_y)$ remains robustly positive inside the realistic spacer-attenuated interfacial Rashba regime (`alpha_R = 0.25 -> 0.45`, retaining `60%–76.5%` of the `SU(2)` boost, far above `La3Ni2O7` `-0.0400`), before turning negative above $\alpha_R^* \approx 0.60\,t_0$ due to strong spin-orbit Van Vleck / Edelstein paramagnetic susceptibility. This gives MBE experimentalists a concrete design rule: **the ultrathin `LaO` spacer is doubly essential**, both to tune $t_\perp \approx 0.63\,t_0$ AND to keep interfacial Rashba splitting below `~0.22 eV`.

---

## Discovery 2: Hund's-Metal Stiffness-vs-Pairing Decoupling in `FeSe (2-Orbital) / LaO / LaNiO3`

Using the exact 2-orbital ($d_{xz}, d_{yz}$) Raghu model with full rotationally invariant Slater-Kanamori interactions ($U_{\text{Fe}} = 6.5$, $U' = U - 2J_H$, $J' = J_H$) coupled to a wide-band `LaNiO3` metallic bus ($t_{\text{bus}} = 1.69, U_{\text{bus}} = 4.31, t_\perp = 0.68$) at matched filling $n_{\text{Fe}} \approx 1.75$ electrons/Fe, we tested BOTH exact charge stiffness (`3×1×(2+1)`, `APBCx` closed shell, `dim = 15,876`) and exact 2D $C_4$-symmetric $s^\pm$ proximity pairing (`2×2×(2+1)`, `PBCx/PBCy`, `dim = 627,264`):

| Hund's Coupling $J_H / U$ | `3×1` `FeSe / LaNiO3` $D_c(q=0)/\pi$ | `3×1` `FeSe / MottCtrl` $D_c(q=0)/\pi$ | `2×2` 2D $P_{s\pm}^{(\text{Fe})}$ (`LaNiO3`) | `2×2` 2D Bus $P_{s\pm}^{(\text{Bus})}$ (`LaNiO3` vs `MottCtrl`) | `2×2` 2D Cross $P_{s\pm}^{(\text{Cross})}$ (`LaNiO3` vs `MottCtrl`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | **`+1.1447`** (`gap=0.153`) | `-0.4760` | `0.4498` | **`0.1463`** vs `0.0222` (**`6.6×`**) | **`+0.0212`** vs `+0.0048` (**`4.4×`**) |
| `0.10` | **`+0.4095`** (`gap=0.124`) | `-0.5827` | — | — | — |
| `0.15` *(real `FeSe`)* | **`-0.1172`** (`gap=0.086`) | `-0.5826` | `0.5089` | **`0.1458`** vs `0.0491` (**`3.0×`**) | **`+0.0288`** vs `+0.0054` (**`5.4×`**) |
| `0.20` *(real `FeSe`)* | **`-0.5360`** (`gap=0.061`) | `-0.4361` | — | — | — |
| `0.25` *(strong Hund)* | **`-0.8282`** (`gap=0.047`) | `-0.3928` | **`0.5780`** | **`0.1489`** vs `0.0229` (**`6.5×`**) | **`+0.0279`** vs `+0.0070` (**`4.0×`**) |

### Key Scientific Verdict (Honest Self-Falsification of Single-Band `FeSe`):
- Turning on realistic Hund's coupling ($J_H / U \in [0.15, 0.25]$) creates a dramatic **stiffness-vs-pairing decoupling**: local 2D $s^\pm$ pairing *strengthens* (`0.450 -> 0.578`) and proximity leakage into the `LaNiO3` bus stays **`6.5×` amplified** (`0.149` vs `0.023`), **yet coherent superfluid charge stiffness $D_c$ collapses sharply across $J_H / U_c \approx 0.14$** (`+1.145 -> -0.117 -> -0.828`) as Hund's spin-triplet locking freezes quasiparticle coherence!
- **Revised Experimental Priority Ranking**: This directly downgrades `FeSe / LaO / LaNiO3` relative to single-band `3d^9` cuprates and nickelates, confirming our **top three physically vetted MBE targets**:
  1. **`(La3Ni2O7)_1 / LaO / (LaNiO3)_1` on `SrLaAlO4`** (`0.73%` strain, zero new MBE elements, `2.41×` `48`-site `D_c`).
  2. **`Bi-2212 / LaO / LaNiO3`** (`0.34%` strain, 100% single-band $d_{x^2-y^2}$, dry-transferable, `178.4 meV` `D_c`, `62.7 meV` `D_s`).
  3. **`Nd0.8Sr0.2NiO2 / LaO / SrIrO3`** (`0.13%` strain, `105.5 meV` `48`-site `D_s`, vetted inside the exact `alpha_R <= 0.22 eV` Rashba survival window).
