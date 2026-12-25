"""Birecki, Stanley and Shapira, Phys. Rev. B 8, 2327 (1973), Appendix B. EuO in a magnetic field.

Classical Heisenberg ferromagnet on the fcc lattice, Eqs. (2.13) and (2.16),
    H = -J Σ_<ij> S_i·S_j - g μ_B H Σ_i Sᶻ_i,
with spins of length [S(S+1)]^½. In terms of unit spins s_i the Boltzmann factor is
    exp(K Σ_<ij> s_i·s_j + z Σ_i sᶻ_i),  K = J S(S+1)/kT,  z = g μ_B [S(S+1)]^½ H/kT.
The paper keeps the full dependence on z. Here log Z is expanded in both K and z.
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_heisenberg())
model.add_exchange(glc.neighbours(cell), -1)

# All terms Kᵏ zʲ of log Z with j ≤ 12 and j + k ≤ 14.
calc = ex.renormalized_high_temperature(model, order=14, field_order=12, arithmetic="rational")
calc.add_observable("Sz", glc.spin("z"))
result = calc.run(threads=8)

# Entry [j][k] is the coefficient of Kᵏ in ∂ʲ log Z/∂zʲ at z = 0, per site.
data = {0: [str(c) for c in result.log_partition().coefficients]}
for j in range(2, 13, 2):
    # The first j powers of 1/T belong to the field.
    data[j] = [str(c) for c in result.field_derivative("Sz", j).coefficients[j:]]

with open("result.json", "w") as f:
    json.dump(data, f)
