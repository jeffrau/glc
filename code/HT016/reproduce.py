"""Oitmaa et al., Phys. Rev. B 88, 220404(R) (2013), Supplementary Tables I-VII. Er2Ti2O7.

Pseudospin 1/2 on the pyrochlore lattice, with exchange written in local axes, Eq. (1),
    H = Σ_<ij> { Jzz Sᶻ_i Sᶻ_j - J± (S⁺_i S⁻_j + S⁻_i S⁺_j) + J±± (γ_ij S⁺_i S⁺_j + h.c.)
                 + Jz± [Sᶻ_i (ζ_ij S⁺_j + ζ*_ij S⁻_j) + (i ↔ j)] },
where ζ = -γ*. High-temperature series in β = 1/T, with energies in kelvin.
"""
import json
from math import sqrt
import numpy as np
import glc

Jpm, Jpp, Jzz, Jzpm = 0.754, 0.487, -0.290, -0.102  # K
gxy, gzz = 6.05, 2.5

# γ_ij between the four spins of a tetrahedron.
w = np.exp(2j*np.pi/3)
gamma = [[0, 1, w, w*w], [1, 0, w*w, w], [w, w*w, 0, 1], [w*w, w, 1, 0]]

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
for position in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    cell.add_site(position)

def pyrochlore(Jzz, Jzpm):
    model = glc.model(cell, spin=0.5)
    for bond in glc.neighbours(cell):
        phase = complex(gamma[bond.a.index][bond.b.index])
        c, s = phase.real, phase.imag
        # The matrix J with S_i·J·S_j equal to the exchange in Eq. (1).
        model.add_exchange(bond, [
            [2*(-Jpm + Jpp*c), -2*Jpp*s, -2*Jzpm*c],
            [-2*Jpp*s, 2*(-Jpm - Jpp*c), -2*Jzpm*s],
            [-2*Jzpm*c, -2*Jzpm*s, Jzz]])
    return model

# Some of these expansions need more than the default limit of 100,000 clusters.
limits = {"max_clusters": 500_000}

# Tables I and II, log Z with two and with all four couplings. The paper reaches β¹².
data = {}
model = pyrochlore(Jzz, Jzpm)
for name, m in [("log Z, two couplings", pyrochlore(0, 0)), ("log Z", model)]:
    # Lattice symmetries that rotate the local axes too leave fewer clusters.
    calc = glc.high_temperature(m, order=11, limits=limits,
                                symmetry={"enabled": True, "action": "spin_space"})
    data[name] = calc.run(threads=8).log_partition().coefficients

# Table III, response to a field along the local x or y axis of every spin. The paper reaches
# β⁸. The order counts two powers of β that belong to the field.
calc = glc.high_temperature(model, order=9, symmetry=True, limits=limits)
for axis in "xy":
    calc.add_expectation(axis, glc.spin(axis))
    calc.add_susceptibility(axis)
result = calc.run(threads=8)
for axis in "xy":
    data["chi " + axis] = result.susceptibility(axis).coefficients

# Tables IV-VI, cumulants per spin of M = Σ_i Sˣ_i or Σ_i Sʸ_i, Eqs. (11)-(14).
# The paper reaches β⁸.
calc = glc.high_temperature(model, order=7, limits=limits)
calc.add_cumulants({"x": glc.spin("x"), "y": glc.spin("y")}, orders=[2, 4, 6])
result = calc.run(threads=8)
for axis in "xy":
    for n in (2, 4, 6):
        data[f"C{n} {axis}"] = result.cumulant(axis, n).coefficients

# Table VII, uniform susceptibility along [111]. Eq. (4) is this field in local axes, one
# operator for each of the four spins. The table stops at β⁶.
x, y, z = glc.spin_components()
u, v = sqrt(2)/3*gxy, sqrt(2/3)*gxy
moment = glc.onsite([gzz*z, -gzz/3*z - 2*u*x, -gzz/3*z + u*x - v*y, -gzz/3*z + u*x + v*y])
calc = glc.high_temperature(model, order=8, symmetry=True, limits=limits)
calc.add_observable("M111", moment)
data["chi 111"] = calc.run(threads=8).susceptibility("M111").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
