"""Morita, J. Phys. Soc. Japan 39, 1217 (1975), Table I. Spin-1/2 Heisenberg magnets.

Uniaxial exchange between nearest neighbours, Eq. (2.1),
    H = -Σ_f Σ_g [J⊥ s⁻_f s⁺_g + J∥ sᶻ_f sᶻ_g]
      = -2 Σ_<fg> [J⊥ (sˣ_f sˣ_g + sʸ_f sʸ_g) + J∥ sᶻ_f sᶻ_g],
since the double sum counts each bond twice. High-temperature series for the uniform
longitudinal susceptibility per spin, through β⁷, on four lattices.
"""
import json
import glc

lattices = {
    "chain": [[1]],
    "square": [[1, 0], [0, 1]],
    "sc": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
}
J_par = 1
# The lattices are bipartite. Turning one sublattice by π about z changes the sign of J⊥, so only
# even powers of J⊥ appear. Through β⁷ they are J⊥⁰ to J⊥⁶, which four values of J⊥ separate.
data = {}
for name, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    data[name] = {}
    for J_perp in range(4):
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell),
                           [[-2*J_perp, 0, 0], [0, -2*J_perp, 0], [0, 0, -2*J_par]])
        # The order counts two powers of β that belong to the field, so 8 gives χ through β⁷.
        calc = glc.high_temperature(model, order=8, arithmetic="rational", symmetry=True)
        calc.add_observable("Sz", glc.spin("z"))
        data[name][J_perp] = calc.run(threads=8).susceptibility("Sz").coefficients_text

with open("result.json", "w") as f:
    json.dump(data, f)
