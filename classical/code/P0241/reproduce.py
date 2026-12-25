"""Saul, Wortis and Stauffer, Phys. Rev. B 9, 4964 (1974), Table I.

Blume-Capel model on the fcc lattice, Eq. (1.1) without a field,
    H = -J Σ_<ij> S_i S_j + Δ Σ_i S_i²,  S_i = 0, ±1,
expanded in K = βJ at fixed βΔ. A free spin has weight 1 for S = 0 and exp(-βΔ) for S = ±1,
so that <S²> = τ = 1/[1 + exp(βΔ)/2]. The table gives each coefficient as a polynomial in τ.
It is tested here at three values of τ. These series are the ones behind the phase diagram
in Saul and Wortis, AIP Conf. Proc. 5, 349 (1972), which does not print them.
"""
import json
from fractions import Fraction
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
bonds = glc.neighbours(cell)
ZZ = [[0, 0, 0], [0, 0, 0], [0, 0, -1]]  # -SᶻSᶻ

# τ = 2/3, or Δ = 0. S is the component Sᶻ of a quantum spin 1.
zero = glc.model(cell, spin=1)
zero.add_exchange(bonds, ZZ)

# τ = 1/2, or exp(βΔ) = 2. The weights 1, 2, 1 of S = -1, 0, 1 are those of the sum of
# two spins 1/2 on each site. Their positions within the cell play no role.
pair_cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
halves = [pair_cell.add_site([0, 0, 0]), pair_cell.add_site([0.1, 0, 0])]
half = glc.model(pair_cell, spin=1/2)
for bond in bonds:
    for a in halves:
        for b in halves:
            half.add_exchange(a, b, bond.shift, ZZ)

data = {}
for name, model, order in [("zero", zero, 8), ("half", half, 6)]:
    calc = glc.high_temperature(model, order=order, arithmetic="rational",
                                algorithm="abstract_graphs")
    calc.add_static_structure_factor({"S": glc.spin("z")})
    result = calc.run(threads=8)
    # Σ_r r² <S_0 S_r>, with r in units of the nearest-neighbour distance √2.
    moment = [Fraction(0)]*(order + 1)
    for (i, j, k), correlation in result.connected_correlations("S", "S").items():
        r2 = Fraction((j+k)**2 + (i+k)**2 + (i+j)**2, 2)
        moment = [m + r2*c for m, c in zip(moment, correlation)]
    data[name] = {"mu": [str(m) for m in moment]}
    if name == "zero":  # Σ_r <S_0 S_r>
        data[name]["chi"] = [str(c) for c in result.variance("S").coefficients]

# τ = 1, or Δ → -∞. Only S = ±1 remains. The order counts two powers of β that belong to
# the field, so 14 gives the susceptibility through K¹².
ising = glc.model(cell, spin=glc.classical_ising())
ising.add_exchange(bonds, -1)
calc = ex.renormalized_high_temperature(ising, order=14, arithmetic="rational")
calc.add_observable("S", glc.spin("z"))
result = calc.run(threads=8)
data["doublet"] = {"log": [str(c) for c in result.log_partition().coefficients],
                   "chi": [str(c) for c in result.susceptibility("S").coefficients[1:]]}

with open("result.json", "w") as f:
    json.dump(data, f)
