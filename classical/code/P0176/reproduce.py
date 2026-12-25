"""Camp, Saul, Van Dyke and Wortis, Phys. Rev. B 14, 3990 (1976), Tables I and II.

Nearest-neighbour Ising model with spin s = 1/2 to 5/2 on the fcc lattice, Eq. (8) at h = 0,
    -H/kT = (K/s²) Σ_<ij> S_i S_j,  S = -s, 1-s, ..., s.
High-temperature series for the pair correlations <S_0 S_r>, in powers of K/s², through
order 8. The paper goes to 12.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
bonds = glc.neighbours(cell)

data = {}
for two_s in range(1, 6):
    model = glc.model(cell, spin=two_s/2)
    model.add_exchange(bonds, [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
    calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs", arithmetic="rational")
    calc.add_static_structure_factor({"S": glc.spin("z")})
    pairs = calc.run(threads=8).connected_correlations("S", "S")
    data[f"fcc{two_s}"] = [[r, [str(c) for c in series]] for r, series in pairs.items()]

# For s = 1/2 the energy goes further. Order 13 of ln Z, with spins ±1 and in powers of K,
# gives the nearest-neighbour correlation through K¹², as in the paper.
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(bonds, -1)
calc = ex.renormalized_high_temperature(model, order=13, arithmetic="rational")
data["ln Z"] = [str(c) for c in calc.run(threads=8).log_partition().coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
