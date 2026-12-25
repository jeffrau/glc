"""Minakawa, Nasu and Koga, Phys. Rev. B 99, 104408 (2019). Kitaev honeycomb model for spin S.

    H = -Jx Σ_<ij>_x Sˣ_i Sˣ_j - Jy Σ_<ij>_y Sʸ_i Sʸ_j - Jz Σ_<ij>_z Sᶻ_i Sᶻ_j
For Jx, Jy << Jz a z bond has two low states, |S,S> and |-S,-S>, the two states of a
pseudospin σ. For integer S they are first coupled at order 4S, by a field:
    H_eff = -J_eff Σ_r σˣ_r,  Eqs. (12) and (14), r = z bonds.
Here J_eff is found for Jy = 0 and Jz = 1, in powers of Jx. Without y bonds the lattice
separates into chains of alternating z and x bonds.

A rotation of both spins of a z bond by π about x takes |a,b> to |-a,-b> and leaves H
unchanged. Even states have σˣ = 1 and odd states σˣ = -1. With every z bond even, or every
one odd, the ground state at Jx = 0 is unique and the energy can be expanded.
"""
import json
import numpy as np
import glc

def z_bond(S, parity):
    """Spins A and B of a z bond, for the states even (1) or odd (-1) under the rotation."""
    m = np.arange(-S, S + 1)
    Sz = np.diag(m)
    # <m|Sˣ|m'> = ½ √(S(S+1) - m m') if m and m' differ by one.
    Sx = np.where(abs(m[:, None] - m) == 1, np.sqrt(S*(S+1) - np.outer(m, m))/2, 0)
    one = np.eye(2*S + 1)

    # The states |a,b> are listed in order, so |-a,-b> is the same distance from the end.
    # The state in the middle is |0,0>, which is even.
    states = np.eye((2*S + 1)**2)
    middle = len(states)//2
    basis = (states[middle+1:] + parity*states[:middle][::-1]) / np.sqrt(2)
    if parity == 1:
        basis = np.vstack([basis, states[middle]])

    def matrix(operator):
        return (basis @ operator @ basis.T).tolist()
    return glc.local_space(matrix(-np.kron(Sz, Sz)), {"SxA": matrix(np.kron(Sx, one)),
                                                      "SxB": matrix(np.kron(one, Sx))})

data = {}
for S in [1, 2, 3]:
    data[S] = {}
    for sector, parity in [("even", 1), ("odd", -1)]:
        cell = glc.unit_cell([1])
        site = cell.add_site([0])  # one z bond
        model = glc.model(cell, sites={site: z_bond(S, parity)})
        # An x bond joins spin B to spin A of the next z bond.
        model.add_product(site, "SxB", site, "SxA", [1], -1)
        result = glc.local_product(model, order=4*S).run(threads=8)
        data[S][sector] = result.energy_per_cell.coefficients  # per z bond

with open("result.json", "w") as f:
    json.dump(data, f)
