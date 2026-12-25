"""El Mendili, Ziman and Zhitomirsky, arXiv:2508.03899v2 (Phys. Rev. B 112, 174433), Sec. III A.

Spin-1 antiferromagnet with easy-axis anisotropy on the square lattice, Eq. (2),
    H = J Σ_<ij> S_i·S_j - D Σ_i (Sᶻ_i)²,  J, D > 0.
As in Eqs. (15) and (16), the transverse exchange (J/2) Σ_<ij> (S⁺_i S⁻_j + S⁻_i S⁺_j) is the
perturbation about the Néel state. A factor λ in front of it counts its order, and J/D stays
fixed. To order λ⁴: the ground-state energy, the T-magnon (one spin goes from ±1 to 0) and
the L-magnon (one spin goes from ±1 to ∓1). The energies are in units of D.
"""
import json
import glc

# Two sublattices. The cell vectors are a₁ = (1, 1) and a₂ = (-1, 1).
cell = glc.unit_cell([1, 1], [-1, 1], coordinates="cartesian")
up, down = cell.add_site([0, 0]), cell.add_site([1, 0])
neel = [[0, 0, 1], [0, 0, -1]]
Sz = glc.spin_components()[2]

# Momenta (kx, ky) in units of π, and the same as k·a₁/2π and k·a₂/2π.
k_points = {"Gamma": (0, 0), "X": (1, 0), "M": (1/2, 1/2), "extra": (1/3, 1/3)}
momenta = [[(kx + ky)/2, (ky - kx)/2] for kx, ky in k_points.values()]

def magnet(J):
    model = glc.model(cell, spin=1)
    for site in (up, down):
        model.set_onsite(site, -Sz**2)
    model.add_exchange(glc.neighbours(cell), J)
    return model

data = {"T": {}, "L": {}}

# T-magnon at the points read from Fig. 2(a). The two sublattices give the same energy.
for n in range(1, 81):
    J = n/40
    calc = glc.ising(magnet(J), axes=neel, order=4, algorithm="sites", symmetry=True)
    calc.add_excitations(momenta=momenta)
    bands = calc.run().band_branches(momenta)
    data["T"][J] = {k: band["branches"][0]["energy"] for k, band in zip(k_points, bands)}

# L-magnon at the points read from Fig. 2(b), and at J/D = 0.4 for the comparison with the
# formulas. GLC treats the reversal as two flips of the same spin and finds it by its energy at
# λ = 0, which is 8J. Two T-magnons on neighbouring sites cost 2D + 7J, the same at J/D = 2.
for J in [0.25, 0.4, 0.5, 0.75, 1, 1.25, 1.5, 1.75]:
    calc = glc.ising(magnet(J), axes=neel, order=4, symmetry=True)
    calc.add_isolated_pair(bare_energy=8*J, momenta=momenta)
    result = calc.run()
    data["L"][J] = {k: point.poles[0].energy.coefficients
                    for k, point in zip(k_points, result.isolated_pair_series())}
    if J == 0.4:
        data["E"] = result.energy.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
