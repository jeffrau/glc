"""Lee, Westwanski and Wang, J. Appl. Phys. 53, 1934 (1982), Table I. Ising model on the fcc lattice.

Spin 1/2 with nearest neighbours, Eq. (2), where the sum counts each pair twice,
    H = -h Σ_i Sᶻ_i - Σ_{i,j} J_ij Sᶻ_i Sᶻ_j.
In terms of σ = 2Sᶻ = ±1 each bond has energy -(J/2) σ_i σ_j. GLC calculates
    H = -Σ_<ij> σ_i σ_j - s Σ_i σ_i.
High-temperature series for ln Z per site and its derivatives with respect to s at s = 0.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# The jth derivative takes j powers of 1/T, which leaves 16 - j for the exchange. Table I
# goes to n = 8. All of its entries through n = 5 need derivatives up to the tenth.
calc = ex.renormalized_high_temperature(model, order=16, field_order=10, arithmetic="rational")
calc.add_observable("spin", glc.spin("z"))
result = calc.run(threads=8)

data = {"0": [str(c) for c in result.log_partition().coefficients]}
for j in range(2, 11, 2):
    data[str(j)] = [str(c) for c in result.field_derivative("spin", j).coefficients[j:]]

with open("result.json", "w") as f:
    json.dump(data, f)
