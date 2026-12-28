"""Hayre et al., Phys. Rev. B 87, 184423 (2013). Yb2Ti2O7 in a magnetic field.

Pseudospin 1/2 on the pyrochlore lattice, with exchange written in local axes, Eq. (1),
    H = Σ_<ij> { Jzz Sᶻ_i Sᶻ_j - J± (S⁺_i S⁻_j + S⁻_i S⁺_j) + J±± (γ_ij S⁺_i S⁺_j + h.c.)
                 + Jz± [Sᶻ_i (ζ_ij S⁺_j + ζ*_ij S⁻_j) + (i ↔ j)] } - μ_B Σ_i h·g_i·S_i,
where ζ = -γ*. Numerical linked cluster expansion in tetrahedra for the magnetization,
heat capacity and entropy. Order 0 is a single spin. Figs. 6 and 7 include thermal sums
through four tetrahedra at 0.2 T along [100] and 0.5 T along [100], [110] and [111].
"""
import csv
import json
from itertools import combinations
import numpy as np
import glc

Jzz, Jpm, Jpp, Jzpm = 0.17, 0.05, 0.05, -0.14  # meV
gxy, gzz = 4.32, 1.80
k_B, mu_B = 0.08617333262, 0.05788381806  # meV/K, meV/T for the moment operator
# SI conversion factors for the local thermal Hamiltonian.
K_per_meV, K_per_T = 1.602176634e-22 / 1.380649e-23, 9.2740100783e-24 / 1.380649e-23

# Local x, y, z directions in cubic coordinates, before normalization.
Z = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
X, Y = Z*[-2, 1, 1], Z*[0, -1, 1]
axes = np.stack((X, Y, Z), axis=1)
x, z = X / np.sqrt(6), Z / np.sqrt(3)
y = np.cross(z, x)

# The bond phase γ is 1, exp(2πi/3) or its conjugate.
phase = [[0, 0, 1, 2], [0, 0, 2, 1], [1, 2, 0, 0], [2, 1, 0, 0]]

def exchange(gamma):
    """Matrix J in meV with S_i·J·S_j equal to the exchange in Eq. (1)."""
    c, s = gamma.real, gamma.imag
    return np.array([
        [2*(-Jpm + Jpp*c), -2*Jpp*s, -2*Jzpm*c],
        [-2*Jpp*s, 2*(-Jpm - Jpp*c), -2*Jzpm*s],
        [-2*Jzpm*c, -2*Jzpm*s, Jzz]])

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
spins = [cell.add_site(r) for r in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2])]
# Each tetrahedron as (spin, cell). One lies inside a cell and one joins four cells.
tetrahedra = [[(0, [0, 0, 0]), (1, [0, 0, 0]), (2, [0, 0, 0]), (3, [0, 0, 0])],
              [(0, [0, 0, 0]), (1, [-1, 0, 0]), (2, [0, -1, 0]), (3, [0, 0, -1])]]
units = [[spins[i].at(shift) for i, shift in t] for t in tetrahedra]

# Each curve fixes the field (T), cluster order and sampled temperatures (K).
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

runs = dict.fromkeys((row["model"], row["direction"], float(row["field"]), int(row["tetrahedra"]))
                     for row in reference)

data = {}
for name, direction, h, order in runs:
    axis = np.array(direction.split(), dtype=int)
    temperatures = {float(row["x"]) for row in reference if row["model"] == name}
    if order == 4:
        if h == 0.5:  # Common thermal grid for orders three and four.
            temperatures.update(float(r["x"]) for r in reference if r["direction"] == direction
                                and float(r["field"]) == h and r["series"] != "M_over_h")
        # Thermal traces need only the local Zeeman energies in kelvin.
        temperatures.update(0.1 * 200**(i/300) for i in range(301))  # 0.1 to 20 K
        model = glc.model(cell, spin=0.5)
        norms = np.sqrt(np.array([6, 2, 3]) * (axis @ axis))
        for spin, frame in zip(spins, axes):
            projection = [gxy, gxy, gzz] * (frame @ axis) / norms
            model.set_field(spin, (h * K_per_T * projection).tolist())
        w = complex(-0.5, np.sqrt(3)/2)
        bonds = [exchange(q) * K_per_meV for q in (1, w, w.conjugate())]
    else:
        # M/h also needs the full moment tensor, with columns in cubic coordinates.
        n = axis / np.linalg.norm(axis)
        model = glc.model(cell, spin=0.5, field=(h*n).tolist(), mu_b=mu_B/k_B)
        for i, spin in enumerate(spins):
            model.set_g(spin, np.column_stack([gxy*x[i], gxy*y[i], gzz*z[i]]).tolist())
        w = np.exp(2j*np.pi/3)
        bonds = [exchange(q) / k_B for q in (1, w, w*w)]

    for t in tetrahedra:
        for (i, a), (j, b) in combinations(t, 2):
            bond = cell.bond(spins[i], spins[j], np.subtract(b, a).tolist())
            model.add_exchange(bond, bonds[phase[i][j]].tolist())

    temperatures = sorted(temperatures)
    limits = dict(nlce_plan_sectors=True, nlce_sector_streaming=True, max_local_workspace_bytes=8*1024**3)
    calc = glc.nlce(model, expansion=glc.units(units), order=order, temperatures=temperatures,
                    arithmetic="double", solver="ed", limits=limits if order == 4 else None)
    if order == 3:
        calc.add_expectation("M", glc.moment((n/(mu_B/k_B)).tolist()))  # in units of μ_B
    result = calc.run(threads=1 if order == 4 else 8)
    quantities = {"C_over_R": result.heat_capacity(), "S_over_R": result.entropy()}
    if order == 3:
        quantities["M"] = result.expectation("M")
    # Cumulative values per spin, starting with the isolated ion.
    data[name] = {"T": temperatures}
    for key, curve in quantities.items():
        data[name][key] = [[v.real for v in row] for row in curve.values]

with open("result.json", "w") as f:
    json.dump(data, f)
