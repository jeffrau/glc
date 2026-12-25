"""Harbus and Stanley, Phys. Rev. B 8, 1141 (1973), Table I. The "meta" model of a metamagnet.

Ising spins on the simple cubic lattice, ferromagnetic in the xy planes and antiferromagnetic
between them, in a uniform field, Eq. (2.3),
    H = -J_xy Σ_<ij>^xy s_i s_j - J_z Σ_<ij>^z s_i s_j - μH Σ_i s_i,  s = ±1,  J_xy = 1,  J_z = -1.
High-temperature series for the uniform and staggered susceptibilities, in powers of J_xy/kT
and h = μH/kT. The two powers add up to ten at most, enough for (J_xy/kT)⁸ h².
"""
import json
import glc
import glc.experimental as ex

# The planes alternate along z, so the cell has two sites.
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 2])
cell.add_site([0, 0, 0])
cell.add_site([0, 0, 1])

def model(field):
    m = glc.model(cell, spin=glc.classical_ising(), field=[0, 0, field])
    # Bonds in a plane join equivalent sites of the cell. Bonds along z join the two sites.
    for bond in glc.neighbours(cell):
        m.add_exchange(bond, -1 if bond.a == bond.b else 1)
    return m

# The order counts two powers of 1/T that belong to the susceptibility.
order = 12

# Uniform: derivatives of ln Z with respect to h at h = 0, as series in J_xy/kT.
# The first j powers of 1/T in the j-th derivative belong to the field.
calc = ex.renormalized_high_temperature(model(0), order=order, field_order=order, arithmetic="rational")
calc.add_observable("m", glc.spin("z"))
result = calc.run(threads=8)
uniform = {j: [str(c) for c in result.field_derivative("m", j).coefficients[j:]]
           for j in range(2, order+1, 2)}

# Staggered: series in 1/T at the uniform fields μH = 0, 1, ..., 5.
staggered = []
for field in range(6):
    calc = ex.renormalized_high_temperature(model(field), order=order, arithmetic="rational")
    calc.add_observable("m_st", glc.spin("z", weights=[1, -1]))
    chi = calc.run(threads=8).susceptibility("m_st").coefficients
    staggered.append([str(c) for c in chi[1:]])  # kTχ_st/Nμ², without the factor 1/T

with open("result.json", "w") as f:
    json.dump({"uniform": uniform, "staggered": staggered}, f)
