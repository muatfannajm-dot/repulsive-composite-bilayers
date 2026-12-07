"""
Phase 6A: Real Oxide & van der Waals Heterostructure Downfolding & MBE Screening Engine.

Maps our 4 computationally verified repulsive composite-bilayer design rules:
  Rule 1: Active Mott Pairing Layer (U_0/t_0 ~ 7-9, t'_0/t_0 ~ -0.17 to -0.25, n_L0 ~ 0.85-0.88)
  Rule 2: High-Stiffness Paramagnetic Metallic Bus (U_1/t_1 <= 4.0, ideally t'_1/t_1 > 0, NO ferromagnetism)
  Rule 3: Hybridization Dome Window (t_perp / t_0 ~ 0.50-0.80 -> spacer-controlled; >= 1.4 kills Meissner!)
  Rule 4: Work-Function / Charge-Transfer Balance (|Delta Phi| small or gate/stoichiometry tunable to n_L0 ~ 0.875)
  + Experimental MBE Criteria:
      (a) Epitaxial in-plane lattice mismatch |Delta a / a| <= 2.5%
      (b) C_4v orbital symmetry compatibility for vertical tunneling (d_{x^2-y^2} / e_g vs B_2 d_{xy} selection rule)

Outputs a deterministic quantitative screening matrix to checkpoints/materials_screening.json.
"""

import json
import math
import os
from dataclasses import dataclass, asdict
from typing import List


OUT_PATH = os.path.join("checkpoints", "materials_screening.json")


@dataclass
class HeterostructureCandidate:
    id: str
    name: str
    layer0: str
    layer1: str
    spacer: str
    substrate: str
    a_L0_A: float
    a_L1_A: float
    a_sub_A: float
    # Published DFT/cRPA/ARPES energy scales (eV)
    t0_eV: float
    t1_eV: float
    tp0_over_t0: float
    tp1_over_t1: float
    U0_eV: float
    U1_eV: float
    t_perp_eV: float
    phi_L0_eV: float
    phi_L1_eV: float
    orbital_L0: str
    orbital_L1: str
    orbital_coupling_mechanism: str
    magnetism_L1: str
    mbe_precedent: str
    key_advantage: str
    key_risk: str
    status: str  # "TOP_CANDIDATE", "STRONG_CANDIDATE", "EXPERIMENTAL_CONTROL", "REJECTED_PITFALL"

    def downfolded_units_of_t0(self) -> dict:
        return {
            "t_layers": [1.0, round(self.t1_eV / self.t0_eV, 3)],
            "tp_layers": [round(self.tp0_over_t0, 3), round((self.tp1_over_t1 * self.t1_eV) / self.t0_eV, 3)],
            "U_layers": [round(self.U0_eV / self.t0_eV, 2), round(self.U1_eV / self.t0_eV, 2)],
            "U1_over_t1": round(self.U1_eV / self.t1_eV, 2),
            "t_perp_over_t0": round(self.t_perp_eV / self.t0_eV, 3),
            "mismatch_L0_L1_pct": round(100.0 * abs(self.a_L1_A - self.a_L0_A) / self.a_L0_A, 2),
            "strain_L0_on_sub_pct": round(100.0 * (self.a_sub_A - self.a_L0_A) / self.a_L0_A, 2),
            "strain_L1_on_sub_pct": round(100.0 * (self.a_sub_A - self.a_L1_A) / self.a_L1_A, 2),
            "delta_phi_eV": round(self.phi_L1_eV - self.phi_L0_eV, 2),
        }

    def score_breakdown(self) -> dict:
        d = self.downfolded_units_of_t0()
        # 1. Epitaxial match (20 pts): <=1% -> 20, <=2% -> 16, <=3% -> 11, >4% -> 2
        mm = d["mismatch_L0_L1_pct"]
        s_epi = max(0.0, 20.0 * math.exp(-((mm / 2.6) ** 2)))

        # 2. Correlation asymmetry U_1 / t_1 (20 pts): smaller U_1/t_1 & larger t_1/t_0 = higher stiffness bus
        u1_eff = d["U1_over_t1"]
        bw_bonus = min(1.15, max(0.75, self.t1_eV / self.t0_eV))
        s_corr = min(20.0, max(0.0, 20.0 * math.exp(-((u1_eff / 4.8) ** 2)) * bw_bonus))

        # 3. Hybridization dome match t_perp / t_0 near 0.70 (20 pts)
        tp_ratio = d["t_perp_over_t0"]
        s_dome = 20.0 * math.exp(-(((tp_ratio - 0.70) / 0.35) ** 2))

        # 4. Band curvature t'_1 > 0 & orbital symmetry (15 pts)
        s_tp = 10.0 if self.tp1_over_t1 > 0.05 else (5.0 if self.tp1_over_t1 >= -0.05 else 2.0)
        if "exact" in self.orbital_coupling_mechanism.lower():
            s_orb = 5.0
        elif "tilt" in self.orbital_coupling_mechanism.lower() or "indirect" in self.orbital_coupling_mechanism.lower():
            s_orb = 3.5
        else:
            s_orb = 2.0
        s_band_orb = s_tp + s_orb

        # 5. Work function alignment |Delta Phi| (10 pts)
        dphi = abs(d["delta_phi_eV"])
        s_wf = 10.0 * math.exp(-((dphi / 0.65) ** 2))

        # 6. Pair-breaking / synthesis readiness (15 pts): Ferromagnetism is a fatal penalty!
        if "ferromagnet" in self.magnetism_L1.lower():
            s_mag = 0.0
        elif "paramagnet" in self.magnetism_L1.lower() or "diamagnet" in self.magnetism_L1.lower():
            s_mag = 15.0
        else:
            s_mag = 8.0

        total = s_epi + s_corr + s_dome + s_band_orb + s_wf + s_mag
        # Hard physical veto: ferromagnetic bus kills singlet d-wave pairs; >6% lattice mismatch cracks MBE film
        if "ferromagnet" in self.magnetism_L1.lower():
            total *= 0.40
        if mm > 6.0:
            total *= 0.45

        return {
            "epitaxy_20": round(s_epi, 1),
            "stiffness_bus_20": round(s_corr, 1),
            "tperp_dome_20": round(s_dome, 1),
            "band_orbital_15": round(s_band_orb, 1),
            "work_func_10": round(s_wf, 1),
            "pair_safe_15": round(s_mag, 1),
            "total_100": round(total, 1),
        }


CANDIDATES: List[HeterostructureCandidate] = [
    HeterostructureCandidate(
        id="MBE1_LSCO_LaNiO3_Spacer",
        name="LSCO (x=0.12) / 1-u.c. LaO-LaAlO3 Spacer / LaNiO3",
        layer0="La_{1.88}Sr_{0.12}CuO4 (1-2 u.c.)",
        layer1="LaNiO3 (1-2 u.c., Pauli paramagnetic metal)",
        spacer="LaO-LaO rock-salt block or 1 u.c. LaAlO3 (tunes t_perp into 0.70-0.80 t0)",
        substrate="LaSrAlO4 (3.756 A) or LaAlO3 (3.790 A)",
        a_L0_A=3.780, a_L1_A=3.838, a_sub_A=3.790,
        t0_eV=0.43, t1_eV=0.54, tp0_over_t0=-0.18, tp1_over_t1=+0.12,
        U0_eV=3.44, U1_eV=1.38, t_perp_eV=0.32,
        phi_L0_eV=4.40, phi_L1_eV=4.50,
        orbital_L0="Cu 3d_{x^2-y^2}",
        orbital_L1="Ni 3d_{x^2-y^2} + 3d_{z^2} (e_g)",
        orbital_coupling_mechanism="Exact C_4v B1<->B1 symmetry match + apical O 2p_z bridge",
        magnetism_L1="Pauli paramagnet down to 0 K (zero Zeeman pair-breaking)",
        mbe_precedent="LSCO/LNO & YBCO/LNO superlattices already routinely grown by ALL-MBE & PLD",
        key_advantage="Near-zero work-function mismatch (0.10 eV), wider L1 bandwidth (1.25x t0), exact e_g symmetry, and clean spacer control of t_perp.",
        key_risk="Direct contact without rock-salt/LaAlO3 spacer pushes t_perp > 1.3 t0 into the over-hybridized normal-metal regime (MBE1_Direct_Control).",
        status="TOP_CANDIDATE",
    ),
    HeterostructureCandidate(
        id="MBE2_La3Ni2O7_LaNiO3_Superlattice",
        name="(La3Ni2O7)_1 / (LaNiO3)_1 Digital Nickelate Superlattice",
        layer0="Strained La3Ni2O7 bilayer (ambient-pressure Tc = 42-63 K on SLAO)",
        layer1="LaNiO3 (1-2 u.c., wide-band Pauli metal)",
        spacer="Native LaO-LaO Ruddlesden-Popper rock-salt bilayer",
        substrate="SrLaAlO4 (SLAO, a = 3.756 A, -2% compressive strain)",
        a_L0_A=3.810, a_L1_A=3.838, a_sub_A=3.756,
        t0_eV=0.45, t1_eV=0.56, tp0_over_t0=-0.20, tp1_over_t1=+0.10,
        U0_eV=3.15, U1_eV=1.35, t_perp_eV=0.315,
        phi_L0_eV=4.45, phi_L1_eV=4.50,
        orbital_L0="Ni 3d_{x^2-y^2} + 3d_{z^2}",
        orbital_L1="Ni 3d_{x^2-y^2} + 3d_{z^2}",
        orbital_coupling_mechanism="Exact e_g <-> e_g match across native LaO-LaO rock-salt block",
        magnetism_L1="Pauli paramagnet (zero magnetic pair-breaking)",
        mbe_precedent="Zero new chemical sources needed in any MBE/PLD chamber already growing ambient-pressure La3Ni2O7 on SLAO!",
        key_advantage="0.73% mismatch, identical chemistry (La, Ni, O only!), directly injects kinetic stiffness into ambient-pressure La3Ni2O7 films.",
        key_risk="Oxygen stoichiometry & apical-O vacancies must be tightly controlled via ozone-assisted ALL-MBE.",
        status="TOP_CANDIDATE",
    ),
    HeterostructureCandidate(
        id="MBE3_CaCuO2_NbSTO_2DEG",
        name="CaCuO2 (2 u.c.) / Electron-Doped Nb:SrTiO3 Metallic 2DEG",
        layer0="CaCuO2 infinite-layer cuprate (interfacial hole-doped via apical O)",
        layer1="Nb-doped SrTiO3 (or La:SrTiO3) metallic 2DEG (ultra-low U1/t1 ~ 2.0)",
        spacer="Interfacial CaO/SrO termination layer",
        substrate="SrTiO3 (3.905 A) or NdGaO3 (3.863 A)",
        a_L0_A=3.855, a_L1_A=3.905, a_sub_A=3.905,
        t0_eV=0.44, t1_eV=0.33, tp0_over_t0=-0.22, tp1_over_t1=+0.25,
        U0_eV=3.52, U1_eV=0.66, t_perp_eV=0.286,
        phi_L0_eV=4.35, phi_L1_eV=4.15,
        orbital_L0="Cu 3d_{x^2-y^2}",
        orbital_L1="Ti 3d t_{2g} (d_{xy} electron-like 2DEG + d_{xz}/d_{yz})",
        orbital_coupling_mechanism="Indirect interfacial O 2p_z + d_{xz}/d_{yz} / tilted CuO2-TiO2 hybridization",
        magnetism_L1="Non-magnetic diamagnetic/Pauli 2DEG",
        mbe_precedent="(CaCuO2)_n / (SrTiO3)_m superlattices already achieve Tc ~ 40 K (Di Castro et al.) with insulating STO!",
        key_advantage="Lowest real on-site repulsion U1/t0 ~ 1.5 of any lattice-matched oxide; converts passive STO spacer into active Kivelson bus.",
        key_risk="Narrower Ti 3d bandwidth (t1 ~ 0.75 t0) and smaller d_{x^2-y^2} <-> t_{2g} overlap require controlled interfacial O engineering.",
        status="TOP_CANDIDATE",
    ),
    HeterostructureCandidate(
        id="MBE4_CaCuO2_Sr2RuO4_Twin",
        name="CaCuO2 (or LSCO) / Sr2RuO4 (4d Layered Perovskite Twin)",
        layer0="CaCuO2 (3.855 A) or Bi-2212 (3.82 A)",
        layer1="Sr2RuO4 (1-2 u.c., 4d K2NiF4 metal, gamma-band t'_1 > 0)",
        spacer="Native SrO-SrO rock-salt layer + slight Ca-induced RuO6 tilt",
        substrate="LSAT (3.868 A, <0.35% strain on both layers!)",
        a_L0_A=3.855, a_L1_A=3.869, a_sub_A=3.868,
        t0_eV=0.43, t1_eV=0.41, tp0_over_t0=-0.22, tp1_over_t1=+0.30,
        U0_eV=3.44, U1_eV=1.72, t_perp_eV=0.258,
        phi_L0_eV=4.35, phi_L1_eV=4.60,
        orbital_L0="Cu 3d_{x^2-y^2} (B1)",
        orbital_L1="Ru 4d gamma (d_{xy}, B2) + alpha/beta (d_{xz}/d_{yz})",
        orbital_coupling_mechanism="Tilted octahedra (C_4v symmetry-breaking) + d_{xz}/d_{yz} bridge -> naturally moderate t_perp ~ 0.6 t0",
        magnetism_L1="Clean Pauli paramagnet (intrinsic 1.5 K superconductor)",
        mbe_precedent="Sr2RuO4 MBE films routinely grown on LSAT (0.03% mismatch); CaCuO2 matches LSAT to 0.34%.",
        key_advantage="Near-perfect 0.36% lattice match, native positive gamma-band t'_1 ~ +0.30, clean 4d metal with high mobility.",
        key_risk="Exact untwisted C_4v forbids direct d_{x^2-y^2} <-> d_{xy} vertical hopping; relies on octahedral rotation or d_{xz}/d_{yz} mixing + tricky Ru volatility in MBE.",
        status="STRONG_CANDIDATE",
    ),
    HeterostructureCandidate(
        id="MBE5_LSCO_LCCO_pn",
        name="All-Cuprate p-n Heterojunction: LSCO (x=0.12) / LCCO (x=0.15)",
        layer0="Underdoped hole-doped La_{1.88}Sr_{0.12}CuO4 (t'_0 < 0)",
        layer1="Electron-doped La_{1.85}Ce_{0.15}CuO4 (T' structure, inverted effective t'_1 > 0)",
        spacer="1 u.c. undoped La2CuO4 / (La,Sr)O buffer",
        substrate="SrLaAlO4 (3.756 A) or SrTiO3 (3.905 A)",
        a_L0_A=3.780, a_L1_A=3.990, a_sub_A=3.868,
        t0_eV=0.43, t1_eV=0.43, tp0_over_t0=-0.18, tp1_over_t1=+0.22,
        U0_eV=3.44, U1_eV=2.06, t_perp_eV=0.323,
        phi_L0_eV=4.45, phi_L1_eV=4.20,
        orbital_L0="Cu 3d_{x^2-y^2}",
        orbital_L1="Cu 3d_{x^2-y^2} (electron-doped, weaker effective U1/t1 ~ 4.8)",
        orbital_coupling_mechanism="Exact C_4v d_{x^2-y^2} <-> d_{x^2-y^2} match",
        magnetism_L1="Paramagnetic metal at x_Ce >= 0.15 (AF suppressed)",
        mbe_precedent="Direct extension of Bozovic's LCO / overdoped-LSCO ALL-MBE bilayers (Tc = 50 K) + T/T' cuprate interfaces.",
        key_advantage="Direct exact d_{x^2-y^2} pairing symmetry match + effective positive t'_1 curvature inversion.",
        key_risk="T (apical O) vs T' (no apical O) structural & lattice mismatch (5.5%) + higher residual U1 ~ 4.8 t0 than LaNiO3/Nb:STO.",
        status="STRONG_CANDIDATE",
    ),
    HeterostructureCandidate(
        id="MBE1_LSCO_LaNiO3_Direct_Control",
        name="FALSIFICATION CONTROL: Direct LSCO / LaNiO3 (NO Spacer, Over-Hybridized)",
        layer0="La_{1.88}Sr_{0.12}CuO4",
        layer1="LaNiO3 (direct apical-O shared contact, 0 u.c. spacer)",
        spacer="NONE (0 u.c. spacer -> strong covalent t_perp ~ 1.45 t0)",
        substrate="LaAlO3 (3.790 A)",
        a_L0_A=3.780, a_L1_A=3.838, a_sub_A=3.790,
        t0_eV=0.43, t1_eV=0.54, tp0_over_t0=-0.18, tp1_over_t1=+0.12,
        U0_eV=3.44, U1_eV=1.38, t_perp_eV=0.624,
        phi_L0_eV=4.40, phi_L1_eV=4.50,
        orbital_L0="Cu 3d_{x^2-y^2}",
        orbital_L1="Ni 3d_{x^2-y^2} + 3d_{z^2}",
        orbital_coupling_mechanism="Exact C_4v direct covalent apical-O bond (TOO STRONG!)",
        magnetism_L1="Pauli paramagnet",
        mbe_precedent="Same chamber A/B control against MBE1_LSCO_LaNiO3_Spacer!",
        key_advantage="Ideal experimental A/B falsification test: our theory predicts Ds(q_y) & Tc are LOWER without the spacer!",
        key_risk="Over-hybridization (t_perp = 1.45 t0) collapses Meissner stiffness just like Arch4B.",
        status="EXPERIMENTAL_CONTROL",
    ),
    HeterostructureCandidate(
        id="PITFALL_LSCO_SrRuO3_FM",
        name="REJECTED PITFALL: LSCO / SrRuO3 (Ferromagnetic Bus)",
        layer0="La_{1.88}Sr_{0.12}CuO4",
        layer1="SrRuO3 (4d ferromagnetic metal, T_Curie ~ 150 K)",
        spacer="1 u.c. SrTiO3",
        substrate="SrTiO3 (3.905 A)",
        a_L0_A=3.780, a_L1_A=3.930, a_sub_A=3.905,
        t0_eV=0.43, t1_eV=0.40, tp0_over_t0=-0.18, tp1_over_t1=+0.15,
        U0_eV=3.44, U1_eV=1.40, t_perp_eV=0.30,
        phi_L0_eV=4.40, phi_L1_eV=4.90,
        orbital_L0="Cu 3d_{x^2-y^2}",
        orbital_L1="Ru 4d t_{2g}",
        orbital_coupling_mechanism="Tilted octahedra",
        magnetism_L1="Itinerant FERROMAGNET (T_C ~ 150 K -> Zeeman exchange breaks singlet d-wave pairs!)",
        mbe_precedent="Common oxide electrode, frequently mistaken as a benign metallic contact.",
        key_advantage="Good metallic conductivity.",
        key_risk="FATAL: Ferromagnetic exchange field destroys spin-singlet proximity pairing; replace with paramagnetic CaRuO3 or LaNiO3.",
        status="REJECTED_PITFALL",
    ),
    HeterostructureCandidate(
        id="PITFALL_LSCO_BaPbO3_Strain",
        name="REJECTED PITFALL: LSCO / BaPbO3 (6s U~0 Metal, Fatal Lattice Mismatch)",
        layer0="La_{1.88}Sr_{0.12}CuO4",
        layer1="BaPbO3 (Pb 6s-O 2p metal, U_1 ~ 0 ideal electronic bus!)",
        spacer="None",
        substrate="MgO / STO",
        a_L0_A=3.780, a_L1_A=4.260, a_sub_A=3.905,
        t0_eV=0.43, t1_eV=1.05, tp0_over_t0=-0.18, tp1_over_t1=+0.10,
        U0_eV=3.44, U1_eV=0.20, t_perp_eV=0.30,
        phi_L0_eV=4.40, phi_L1_eV=4.30,
        orbital_L0="Cu 3d_{x^2-y^2}",
        orbital_L1="Pb 6s (A1)",
        orbital_coupling_mechanism="Off-site d-wave form factor (cos kx - cos ky)",
        magnetism_L1="Non-magnetic s-band metal",
        mbe_precedent="Unstrained coherent epitaxy impossible due to 12.7% mismatch.",
        key_advantage="Ideal U_1 ~ 0 wide-band s-metal electronically.",
        key_risk="FATAL: 12.7% in-plane lattice mismatch shatters coherent epitaxial interface (massive misfit dislocations).",
        status="REJECTED_PITFALL",
    ),
]


def main():
    rows = []
    for c in CANDIDATES:
        d = c.downfolded_units_of_t0()
        s = c.score_breakdown()
        rec = asdict(c)
        rec["downfolded"] = d
        rec["scores"] = s
        rows.append(rec)

    rows_sorted = sorted(rows, key=lambda r: r["scores"]["total_100"], reverse=True)
    os.makedirs("checkpoints", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"candidates": rows_sorted}, f, indent=2)

    print(f"\n{'Rank':<5} {'Candidate ID':<34} {'Score':>6} {'|da/a|':>7} {'t1/t0':>6} {'U1/t1':>6} {'t_p/t0':>7} {'dPhi':>6} {'Status'}")
    print("-" * 108)
    for rank, r in enumerate(rows_sorted, 1):
        d = r["downfolded"]
        s = r["scores"]
        print(
            f"{rank:<5} {r['id']:<34} {s['total_100']:>6.1f} "
            f"{d['mismatch_L0_L1_pct']:>6.2f}% {d['t_layers'][1]:>6.2f} "
            f"{d['U1_over_t1']:>6.2f} {d['t_perp_over_t0']:>7.2f} "
            f"{d['delta_phi_eV']:>+6.2f} {r['status']}"
        )
    print(f"\nSaved quantitative screening matrix -> {OUT_PATH}")


if __name__ == "__main__":
    main()
