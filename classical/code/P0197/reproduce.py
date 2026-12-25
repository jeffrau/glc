"""Harbus and Stanley, Phys. Rev. B 8, 1156 (1973), Table I. The "nnn" model of a metamagnet.

Ising spins on the simple cubic lattice in a uniform field, with antiferromagnetic exchange
between nearest neighbours and ferromagnetic exchange between second neighbours, Eq. (1.1),
    H = -J1 Σ_<ij> s_i s_j - J2 Σ_[ij] s_i s_j - μH Σ_i s_i,  s = ±1,  J1 = -1,  J2 = 1/2.
High-temperature series for the uniform and staggered susceptibilities, in powers of β = 1/kT
and h = μH/kT. The two powers add up to six at most.
"""
import json
import glc
import glc.experimental as ex

# Two interpenetrating fcc sublattices.
cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
cell.add_site([1, 0, 0])

def model(field):
    m = glc.model(cell, spin=glc.classical_ising(), field=[0, 0, field])
    m.add_exchange(glc.neighbours(cell), 1)
    m.add_exchange(glc.neighbours(cell, shell=2), "-1/2")
    return m

# The order counts two powers of 1/T that belong to the susceptibility.
order = 8

# Uniform: derivatives of ln Z with respect to h at h = 0, as series in β.
# The first j powers of 1/T in the j-th derivative belong to the field.
calc = ex.renormalized_high_temperature(model(0), order=order, field_order=order, arithmetic="rational")
calc.add_observable("m", glc.spin("z"))
result = calc.run(threads=8)
uniform = {j: [str(c) for c in result.field_derivative("m", j).coefficients[j:]]
           for j in range(2, order+1, 2)}

# Staggered: series in 1/T at the uniform fields μH = 0, 1, 2, 3.
staggered = []
for field in range(4):
    calc = ex.renormalized_high_temperature(model(field), order=order, arithmetic="rational")
    calc.add_observable("m_st", glc.spin("z", weights=[1, -1]))
    chi = calc.run(threads=8).susceptibility("m_st").coefficients
    staggered.append([str(c) for c in chi[1:]])  # kTχ_st/Nμ², without the factor 1/T

with open("result.json", "w") as f:
    json.dump({"uniform": uniform, "staggered": staggered}, f)
