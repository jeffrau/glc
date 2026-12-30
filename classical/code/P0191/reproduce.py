"""Katsura, Prog. Theor. Phys. 20, 192 (1958). Square-lattice Ising model in a field.

The Boltzmann weight is exp(K Σ_<ij> s_i s_j + C Σ_i s_i), Eq. (2.2), with
    s = ±1,  K = J/2kT,  C = mH/kT.
Double series for ln Z per spin in K and C.
"""
import json
from math import factorial
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)

# The order counts the powers of K and C together, so this gives Kᵐ Cⁿ for m + n ≤ 23 and n ≤ 12. compare.py
# needs K¹⁵ C⁸ for the free energy at fixed magnetization, and K⁶ C¹² for Ω₁₂. There are over 100,000
# graphs. max_clusters adds a count limit to the workspace budget.
calc = ex.renormalized_high_temperature(model, order=23, field_order=12, arithmetic="rational",
                                        limits={"max_clusters": 9_000_000})
calc.add_observable("s", glc.spin("z"))
result = calc.run(threads=8)

# The coefficient of Cⁿ is the nth field derivative over n!. Odd powers vanish.
data = {0: [str(c) for c in result.log_partition().coefficients]}
for n in range(2, 13, 2):
    derivative = result.field_derivative("s", n).coefficients[n:]
    data[n] = [str(c / factorial(n)) for c in derivative]

with open("result.json", "w") as f:
    json.dump(data, f)
