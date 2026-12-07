"""
Mean-Field (Hartree-Fock / Bogoliubov-de Gennes) Initializers for the AGP Pairing Matrix F.

Generates physically motivated initial pairing orbitals F_{ij} (and unpaired orbitals
psi_{i,m} when N_up > N_dn) covering all competing phases of the underdoped 2D Hubbard model:
  1. Paramagnetic Fermi sea (uniform hopping t, t'_eff)
  2. Antiferromagnetic (Neel) SDW
  3. Uniform d-wave BCS superconductor
  4. Vertical/Horizontal Stripe SDW + CDW (period-8 filled stripes, period-4 half-filled stripes)
  5. Coexisting Stripe (SDW + CDW) + d-wave BCS (both in-phase and PDW/anti-phase pairing)
"""

import numpy as np
from lattice import Lattice


def build_bdg_pairing_matrix(
    lattice: Lattice,
    n_up: int,
    n_dn: int,
    t: float = 1.0,
    tp_eff: float = 0.0,
    delta_d: float = 0.2,
    m_afm: float = 0.0,
    stripe_period: int = 0,
    m_stripe: float = 0.0,
    v_cdw: float = 0.0,
    pdw_sign_flip: bool = False,
    mu_shift: float = 0.0,
    noise: float = 1e-3,
    seed: int = 42,
) -> np.ndarray:
    """
    Construct initial AGP matrix F of shape (N, N + (n_up - n_dn)).
    For n_up == n_dn, F has shape (N, N).
    For n_up > n_dn, F[:, :N] is the pairing matrix and F[:, N:] holds unpaired spin-up orbitals.
    """
    assert n_up >= n_dn, "Convention requires n_up >= n_dn"
    rng = np.random.default_rng(seed)
    N = lattice.n_sites
    n_ex = n_up - n_dn

    # Base single-particle hopping matrix
    T = lattice.build_hopping_matrix(t=t, tp=tp_eff)

    # Diagonal site potentials: charge (mu_i) and staggered magnetic field (h_i)
    v_site = np.zeros(N, dtype=np.float64)
    h_site = np.zeros(N, dtype=np.float64)

    for i in range(N):
        x, y = int(lattice.coords[i, 0]), int(lattice.coords[i, 1])
        stag = 1.0 if ((x + y) % 2 == 0) else -1.0

        # Uniform Neel AFM
        h_site[i] += m_afm * stag

        # Vertical stripe along x (domain walls running along y)
        if stripe_period > 0:
            # Charge density wave: hole-rich stripes at maxima of v_site (higher energy -> fewer electrons)
            # For period L_c: charge modulates with wavevector Q_c = 2*pi / L_c
            # Spin modulates with wavevector Q_s = (pi - pi/L_c, pi), i.e., pi-phase shift across each hole stripe!
            # Center hole stripe at x = (stripe_period - 1)/2 (bond-centered) or integer x (site-centered)
            phase_c = 2.0 * np.pi * (x + 0.5) / stripe_period
            phase_s = np.pi * (x + 0.5) / stripe_period
            # cos(phase_c) = -1 at x ~ L_c/2 - 0.5 -> make hole-rich where |sin(phase_s)| is small (domain wall!)
            # At sin(phase_s) = 0 (phase_s = 0, pi): domain wall of AFM!
            # Wait: cos(2 * phase_s) = 1 at phase_s = 0, pi (domain walls), -1 in AFM bulk!
            v_site[i] += v_cdw * np.cos(phase_c)
            h_site[i] += m_stripe * stag * np.sin(phase_s)

    # Choose chemical potential mu automatically to target n_dn pairs (or half-way between occupied/unoccupied)
    H_up_0 = T + np.diag(v_site - h_site)
    H_dn_0 = T + np.diag(v_site + h_site)
    evals_up, evecs_up = np.linalg.eigh(H_up_0)
    evals_dn, evecs_dn = np.linalg.eigh(H_dn_0)

    if 0 < n_dn < N:
        mu_auto = 0.5 * (0.5 * (evals_up[n_dn - 1] + evals_up[n_dn]) +
                         0.5 * (evals_dn[n_dn - 1] + evals_dn[n_dn]))
    elif n_dn == N:
        mu_auto = max(evals_up[-1], evals_dn[-1]) + 1.0
    else:
        mu_auto = min(evals_up[0], evals_dn[0]) - 1.0
    mu = mu_auto + mu_shift

    # Pure Slater determinant case (delta_d == 0)
    if abs(delta_d) < 1e-12:
        # F_pair = U_up[:, :n_dn] @ U_dn[:, :n_dn].T
        F_pair = evecs_up[:, :n_dn] @ evecs_dn[:, :n_dn].T
        if noise > 0:
            F_pair = F_pair + rng.normal(0.0, noise, size=(N, N))
    else:
        # Build d-wave pairing matrix Delta_{ij} (symmetric for spin singlet)
        Delta = np.zeros((N, N), dtype=np.float64)
        for i, j, ph in lattice.x_bonds:
            mod = 1.0
            if stripe_period > 0 and pdw_sign_flip:
                xm = 0.5 * (lattice.coords[i, 0] + lattice.coords[j, 0])
                mod = np.sin(np.pi * (xm + 0.5) / stripe_period)
            Delta[i, j] += delta_d * ph * mod
            Delta[j, i] += delta_d * ph * mod
        for i, j, ph in lattice.y_bonds:
            mod = 1.0
            if stripe_period > 0 and pdw_sign_flip:
                xm = float(lattice.coords[i, 0])
                mod = np.sin(np.pi * (xm + 0.5) / stripe_period)
            Delta[i, j] -= delta_d * ph * mod
            Delta[j, i] -= delta_d * ph * mod

        H_up = H_up_0 - mu * np.eye(N)
        H_dn = H_dn_0 - mu * np.eye(N)

        # 2N x 2N BdG Hamiltonian in basis (c_up, c+_dn)
        H_bdg = np.zeros((2 * N, 2 * N), dtype=np.float64)
        H_bdg[:N, :N] = H_up
        H_bdg[:N, N:] = Delta
        H_bdg[N:, :N] = Delta.T
        H_bdg[N:, N:] = -H_dn.T

        evals, evecs = np.linalg.eigh(H_bdg)
        # Lowest N eigenstates (negative energy branch):
        U_neg = evecs[:N, :N]
        V_neg = evecs[N:, :N]

        # F = U_neg @ inv(V_neg), clamping tiny singular values of V_neg to `reg`
        # (NOT Tikhonov s/(s^2+reg^2), which wrongly zeroes out occupied nodal states where Delta_k=0 -> v_k^-=0!)
        sv_u, sv_s, sv_vt = np.linalg.svd(V_neg, full_matrices=False)
        s_max = sv_s[0] if len(sv_s) > 0 else 1.0
        reg = 5e-3 * s_max
        s_inv = 1.0 / np.maximum(sv_s, reg)
        V_inv = (sv_vt.T * s_inv) @ sv_u.T
        F_pair = U_neg @ V_inv

        # Normalize F_pair so RMS entry is O(1) (prevents determinant overflow/underflow)
        scale = np.sqrt(np.mean(F_pair * F_pair)) + 1e-12
        F_pair = F_pair / scale
        if noise > 0:
            F_pair = F_pair + rng.normal(0.0, noise, size=(N, N))

    # Normalize F_pair to well-conditioned Frobenius scale
    scale = np.sqrt(np.mean(F_pair * F_pair)) + 1e-12
    F_pair = F_pair / scale

    if n_ex == 0:
        return F_pair

    # For n_up > n_dn, append unpaired spin-up orbitals (from H_up_0 orbitals around Fermi level)
    F_full = np.zeros((N, N + n_ex), dtype=np.float64)
    F_full[:, :N] = F_pair
    for m in range(n_ex):
        orb = evecs_up[:, n_dn + m].copy()
        orb /= (np.sqrt(np.mean(orb * orb)) + 1e-12)
        if noise > 0:
            orb += rng.normal(0.0, noise, size=N)
        F_full[:, N + m] = orb
    return F_full
