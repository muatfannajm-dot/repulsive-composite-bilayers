# Composite Repulsive Bilayers: Breaking the High-$T_c$ Phase-Coherence Bottleneck

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24935630.svg)](https://doi.org/10.5281/zenodo.24935630)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Numba JIT](https://img.shields.io/badge/Numba-JIT%20Parallel-green.svg)](https://numba.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Sign-Problem-Free `complex128` `SU(2) S=0` Pfaffian mVMC + 4-Channel Hubbard-Band-Resolved Variational Kubo-Backflow + Exact Diagonalization + Real Oxide MBE Synthesis Blueprint**

This repository contains the complete, deterministic codebase, machine-precision verification suites, raw JSON checkpoints, publication figures, and `arXiv`-ready `LaTeX` manuscript investigating whether **purely repulsive composite bilayers** ($U_0 = 8t$ Mott layer coupled to a high-mobility metallic bus $U_1 \lesssim 4t$) simultaneously break the Emery–Kivelson superfluid stiffness bottleneck and stabilize long-range $d$-wave superconductivity up to **48 sites (`6×4×2`, exact hole doping $\delta = 1/8$)**, together with direct downfolded simulations of real epitaxially matched oxide heterostructures for atomic-layer MBE synthesis.

---

## Key Scientific & Algorithmic Results

1. **Four-Channel Hubbard-Band Variational Kubo-Backflow (`hubbard_vmc/kubo_4ch_vmc.py`)**:
   - Solves the $q = 0$ center-of-mass ($Q_x = 0$) singlet-locking ceiling in translation-invariant `SU(2)` Pfaffians and the catastrophic `32.6%` failure of single-channel Krylov backflow in layer-asymmetric $U = (8, 0)$ bilayers.
   - Splitting the Peierls current into `(L0_coh, L0_UHB, L1_coh, L1_UHB)` boosts exact `3×2×2` ED paramagnetic screening from **`32.6%` → `92.9%`** on `Kivelson` (`84.2%–93.0%` across all phases), matches Fock-space matrix algebra to **`1.8 × 10⁻¹⁶`**, matches SR-optimized `3×2×2` Mott and Rung-Insulator ED to `0.38σ` / `0.72σ`, and cancels **`93.6%`** of $K_{\text{dia}}$ on the `32`-site half-filled Mott null control ($D_c/\pi = +0.028 \pm 0.042$, `0.67σ` from zero).
2. **Purely Repulsive Proximity Equilibration & Three-Phase Discrimination (`U = (8, 0), V = (0, 0)`)**:
   - On `48` sites (`6×4×2`, $\delta = 1/8$), the non-interacting metal layer ($U_1 = 0$) equilibrates to **`97%`** of Layer 0's long-range $d$-wave pairing plateau at $r_{\max} = 3.61$ ($P_d^{(L_1)} = 0.0133 \pm 0.0014$, `9.8σ`), expanding $K_{\text{dia}}$ by `1.97×–2.30×` over `La3Ni2O7`.
   - On `32` sites, purely repulsive `Arch4C` ($t_\perp = 0.75$) wins **both** zero-field charge stiffness $D_c^{(4\text{ch})}(q=0)/\pi = +0.549 \pm 0.026$ (**`+59%`** above `La3Ni2O7`, `7.2σ`) and transverse Meissner stiffness $D_s^{(4\text{ch})}(q_y)/\pi = +0.289 \pm 0.036$ (**`2.47×`** `La3Ni2O7`, `8.1σ`), while over-hybridized `Arch4B` ($t_\perp = 1.50$) collapses in Meissner stiffness to $-0.64 \pm 0.75$ despite large Drude weight.
3. **Realistic Oxide Repulsion Ceiling (`U_1 <= 4.0 t_0`) & Interaction-Shifted Dome**:
   - Direct `32`-site simulations prove that `+37%` to `+47%` stiffness amplification and `>100%` proximity pairing survive nonzero metallic repulsion up to **`U_1 = 4.0 t_0`** before dropping back to the `La3Ni2O7` baseline at `U_1 = 6.0 t_0`.
   - Moderate correlations in real **`LaNiO3`** (`U_1 = 3.2 t_0, t_1 = 1.25 t_0`) protect Layer 1 against `U_1 = 0` Meissner collapse, shifting the MBE synthesis window upward to **$t_\perp \in [0.75, 1.45] t_0$** and peaking at **$D_s^{(4\text{ch})}(q_y)/\pi = +0.299 \pm 0.038$ (`2.56× La3Ni2O7`, `7.9σ`)** before collapsing at $t_\perp = 2.20 t_0$.
4. **Top Ready-to-Grow Oxide MBE Superlattices**:
   - **`(La3Ni2O7)_1 / (LaNiO3)_1` on `SrLaAlO4`** (Score `96.3/100`, `0.73%` mismatch, zero new chemical sources in existing ambient-pressure `La3Ni2O7` chambers): highest purely repulsive pairing $P_d^{(L_0)} = 0.0304$ (`2.64×`) and highest charge stiffness $D_c = +0.575$ (`+67%`).
   - **`La_{1.88}Sr_{0.12}CuO4 / LaNiO3` on `LaAlO3`** (Score `90.9/100`, `1.53%` mismatch): highest real-oxide Meissner stiffness $D_s(q_y) = +0.299$ (`2.56×`).
   - **Rejected Pitfalls**: Ferromagnetic `SrRuO3` (`20.8/100`, breaks spin-singlet pairs) and `BaPbO3` (`31.4/100`, `12.7%` lattice mismatch).

5. **Version 2.0 Breakthrough — Scale-Invariant Diagonal Preconditioning (`D^{-1} M D^{-1}`) & `48`-Site Real-Oxide MBE Proof (`checkpoints/v2_48site_mbe.json`)**:
   - Eliminates `rcond` scale-mismatch truncation across `500×` channel ratios (`3.66 -> 2.27e-15`), strictly restoring $D^{(4\text{ch})} \le D^{(2\text{ch})} \le D^{(1\text{ch})} \le K_{\text{dia}}$ on all `48`-site bilayers (`48site_Kivelson_PureU8_U0`: $D_c^{(4\text{ch})} = +0.458 \pm 0.046$, `10.1σ`, `1.92× La3Ni2O7`; $D_s^{(4\text{ch})}(q_y) = +0.158 \pm 0.056$, `1.55×`).
   - **Critical `32 → 48` site MBE finding**: On `48` sites (`δ = 1/8, r = 3.61`), direct strong contact (`t_perp = 1.25–1.45`) re-triggers over-hybridization suppression (`LSCO/LaNiO3` direct collapses to $D_s(q_y) = -0.010$ and drops `4×` in $P_d^{(L_0)}$), whereas **spacer-controlled** **`(La3Ni2O7)_1 / LaO / (LaNiO3)_1` (`t_perp = 0.70`)** (`D_c = +0.575 ± 0.029`, **`2.41× La3Ni2O7`, `19.8σ`**, `D_s(q_y) = +0.143`) and **`LSCO / LaO–LaAlO3 / LaNiO3` (`t_perp = 0.75`)** (`D_c = +0.507 ± 0.036`, **`2.13× La3Ni2O7`, `14.1σ`**, `D_s(q_y) = +0.154`, `5.5σ–5.7σ` ODLRO) win decisively!

---

## Publication Figures

| Validation & 32-Site Discrimination | 48-Site Scaling & ODLRO Plateaus |
| :---: | :---: |
| ![Fig 1](paper/figures/fig1_kubo_validation_and_32site.png) | ![Fig 2](paper/figures/fig2_scaling_48site_odlro.png) |

| Realistic-$U_1$ Cliff & Interaction-Shifted Dome | Quantitative MBE Oxide Blueprint |
| :---: | :---: |
| ![Fig 3](paper/figures/fig3_real_materials_u1_and_dome.png) | ![Fig 4](paper/figures/fig4_mbe_synthesis_blueprint.png) |

| Version 2.0: 48-Site Preconditioned Real Oxide MBE Proof (Spacer vs. Direct) |
| :---: |
| ![Fig 5](paper/figures/fig5_v2_48site_real_mbe.png) |

---

## Quick Start & Reproducibility

```bash
pip install -r requirements.txt

# 1. Run fast machine-precision verification suite (< 25 seconds on CPU):
#    ED Ward identity + complex128 Parlett-Reid/Fock + 4-ch Kubo 1.8e-16 Fock + MBE screening
python reproduce_all.py --verify

# 2. Regenerate all 4 vector PDF + 300 DPI PNG publication figures directly from checkpoints/
python reproduce_all.py --figures

# 3. Re-run full production campaigns (optional; all outputs already cached in checkpoints/)
python hubbard_vmc/run_4ch_kubo_32_48.py
python hubbard_vmc/run_real_materials_32.py
```

---

## Repository Structure

- `paper/manuscript_arxiv.tex` & `paper/references.bib` — Complete `REVTeX 4.2` `arXiv`-ready manuscript & bibliography
- `paper/generate_figures.py` & `paper/figures/` — Deterministic figure generator and `300 DPI` `PDF`/`PNG` outputs
- `manuscript_heterobilayer.md` — Full Markdown manuscript with direct workspace cross-links
- `reproduce_all.py` — One-command verification and figure regeneration harness
- `hubbard_vmc/` — Core engines and benchmarks:
  - `heterobilayer_ed.py`, `stiffness_ed.py`, `test_stiffness_ed.py`, `explore_heterobilayer_ed.py` — Exact Diagonalization (`ED`) engines & Ward-identity suites
  - `complex_pfaffian_vmc.py`, `test_complex_pfaffian.py` — `complex128` `SU(2) S=0` Pfaffian mVMC + Holon–Doublon backflow + layer-resolved Hellmann–Feynman current
  - `kubo_4ch_vmc.py`, `test_4ch_kubo_ed.py`, `test_kubo_4ch_vmc.py` — 4-Channel Hubbard-Band-Resolved Variational Kubo-Backflow engine & tests
  - `run_4ch_kubo_32_48.py`, `polish_48site_kubo.py`, `measure_meissner_hf_32_48.py` — `32`-site & `48`-site production campaigns
  - `materials_screening.py`, `run_real_materials_32.py` — Quantitative oxide MBE downfolding, `U_1` tolerance sweep, and real-material simulations
- `checkpoints/` — Verbatim JSON outputs (`kubo_4ch_32_48.json`, `meissner_hf_32_48.json`, `real_materials_32.json`, `materials_screening.json`, `heterobilayer_exact_ed.json`, `stiffness_exact_ed.json`)

---

## Honest Limitations

- Transverse $q_y = 2\pi / L_y$ measurements on $L_y = 4$ retain finite orbital susceptibility $\chi_{\text{orb}} q_y^2$; full thermodynamic extrapolation requires $L_y = 6, 8$ on multi-GPU clusters.
- On `48`-site `6×4×2` $U_1 = 0$ bilayers, low-energy metallic modes create SVD `rcond` sensitivity in `4ch` at $q = 0$ (transparently documented via strict `2ch` variational bounds in `manuscript_heterobilayer.md`); diagonal preconditioning ($D^{-1/2} M D^{-1/2}$) and 2nd-order Krylov terms are natural extensions.
- Single-band downfolded oxide parameters should be refined with full multi-orbital interface `DFT+cRPA` relaxation prior to final thin-film growth optimization.

---

## Author & AI Assistance Disclosure

- **Author**: Mustafa Najm (Independent Researcher)
- **AI Assistance Disclosure**: In accordance with APS and `arXiv` transparency guidelines, the author discloses that an AI research and coding assistant (**Neon**, running on Antigravity / Google DeepMind) was used to assist in writing numerical kernels, running automated machine-precision verification suites, generating figures, and drafting the manuscript. All calculations are 100% deterministic and independently reproducible from the open source code and checkpoints in this repository.

---

## Citation

```bibtex
@misc{Najm2026CompositeBilayers,
  title     = {Breaking the High-$T_c$ Phase-Coherence Bottleneck in Repulsive Composite Bilayers:
               Four-Channel Kubo-Backflow Stiffness, Proximity Equilibration, and Oxide MBE Blueprint},
  author    = {Najm, Mustafa},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.0.0},
  doi       = {10.5281/zenodo.24935630},
  url       = {https://doi.org/10.5281/zenodo.24935630}
}
```
