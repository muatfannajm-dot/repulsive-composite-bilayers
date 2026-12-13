# FormalGen Reference Notes (Saved for Future Compositional Discovery)

- **Title**: *FormalGen: Agentic formalization and verification of physical mechanisms for compositional design*
- **Authors**: Lee Marom, Markus J. Buehler (MIT)
- **arXiv ID**: [`arXiv:2611.41809v1`](https://arxiv.org/abs/2611.41809v1) (Submitted 30 Nov 2026; `cs.AI`, `cond-mat.mtrl-sci`, `cs.LO`)
- **DOI**: `10.48550/arXiv.2611.41809`
- **Source Post**: `https://x.com/ProfBuehlerMIT/status/2130251572093276311`

## Core Architecture & Ideas to Reuse Later
1. **Typed Mechanism Blocks (Category-Theoretic Diagrams)**: Each published physical mechanism is formalized as a typed block specifying exact inputs, outputs, domain-of-validity constraints, and coupling morphisms.
2. **Formal Consistency Gate (`Lean` Verification)**: Before running expensive numerical solvers, compositional chains are checked formally for interface compatibility and domain preservation (reducing candidate search space by ~97% vs. naive connectivity ranking).
3. **Genetic / Combinatorial Exploration & Proof Reuse**: Growing a library from 8 to 32 verified mechanisms increased certified two-mechanism chains 27-fold (`nearly 60,000` novel chains from 32 mechanisms).
4. **Downstream Physics Simulation**: Only verified candidate compositions are passed to numerical physics solvers (e.g., finite-element / JAX / quantum solvers).

## Potential Application to Our Quantum Materials Program (Phase 2 Future Idea)
Rather than altering our completed `v2.0.0` repulsive composite-bilayer manuscript (`10.5281/zenodo.24942358`), FormalGen's **interface-and-domain compatibility ranking** can power an automated large-scale screening pipeline over dozens of layered superconductors (`CuO2`, `NiO2`, `FeSe`, `NbSe2`), metallic buses (`LaNiO3`, `Sr2RuO4`, `Nb:STO`, `SrVO3`), and spacers (`LaO`, `LaAlO3`, `hBN`), enforcing `C_4v` orbital selection rules, `U_1 <= 4 t_0`, `|da/a| <= 2.5%`, work-function balance, and non-ferromagnetic safety *before* invoking `SU(2)` Pfaffian + 4-channel Kubo-backflow `mVMC`.
