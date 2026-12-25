"""Hamer, Oitmaa, Zheng and McKenzie, Phys. Rev. B 74, 060402(R) (2006).

Transverse Ising model, Eq. (9),
    H = Σ_i (1 - σᶻ_i) - λ Σ_<ij> σˣ_i σˣ_j,
on the chain and the square lattice, expanded in λ about the state with every spin up. This
calculates the energy E(k) of one flipped spin and its spectral weights S_1p^xx(k) and S_1p^yy(k),
the part of the structure factor of S = σ/2 that comes from states with one flipped spin.
"""
import json
import glc

# The field is along x here and the coupling along z. The paper's x is z here, and y stays y.
lattices = {
    # Momenta in units of 2π. The chain is solved exactly, so its order is a free choice.
    "chain": (glc.unit_cell([1]), 10, [[0], [1/4], [1/2]]),
    # The paper prints E through λ⁴ and the weight through λ³.
    "square": (glc.unit_cell([1, 0], [0, 1]), 4, [[0, 0], [1/4, 0], [1/4, 1/4], [1/2, 1/4], [1/2, 1/2]]),
}
data = {}
for name, (cell, order, momenta) in lattices.items():
    cell.add_site([0]*len(momenta[0]))
    # With σ = 2S, the field on S is 2 and the exchange -4. The constant is left out.
    model = glc.model(cell, spin=0.5, field=[2, 0, 0])
    model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -4]])

    calc = glc.high_field(model, order=order)
    calc.add_excitations(momenta=momenta)
    calc.add_dynamical_structure_factor({"Sz": glc.spin("z"), "Sy": glc.spin("y")})
    result = calc.run()

    # One series in λ for each momentum.
    data[name] = {"energy": [result.band_series(k).coefficients for k in momenta]}
    for probe in ["Sz", "Sy"]:
        data[name][probe + " weight"] = [result.one_particle_weight(probe, momentum=k).coefficients
                                         for k in momenta]

with open("result.json", "w") as f:
    json.dump(data, f)
