"""Butera and Comi, Phys. Rev. B 72, 014442 (2005), Table II.

Scalar field φ on the body-centred cubic lattice, Eq. (1),
    H = -K Σ_<ij> φ_i φ_j + Σ_i V(φ_i²),  V(φ²) = φ² + g0 (φ² - 1)²,
where H stands for the paper's KH. The paper expands the susceptibility, the fourth field derivative
and the second moment of <φ_0 φ_r> in powers of K at fixed g0.

GLC has no spin with the weight exp(-V). But V enters each coefficient only through the averages
<φ²ᵏ> on a free site, and the polynomial in these averages is the same for every V. It can be found
from other spins. The z component of a unit vector is uniform between -1 and 1. The model
    H = -Σ_<ij> z_i z_j - t Σ_i z_i²ᵃ
at inverse temperature K gives it the weight exp(Kt z²ᵃ), and different a and t give different
averages. compare.py finds the polynomials and inserts the averages for V.
"""
import json
from itertools import combinations_with_replacement
import glc
import glc.experimental as ex

# In these coordinates the eight neighbours are at (±1, ±1, ±1).
cell = glc.unit_cell([-1, 1, 1], [1, -1, 1], [1, 1, -1])
site = cell.add_site([0, 0, 0])
z = glc.spin_components()[2]
zz = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]

def z_model(a, t):
    model = glc.model(cell, spin=glc.classical_heisenberg())
    bonds = model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
    model.set_onsite(site, -t*z**(2*a))
    return model, bonds

# Second and fourth field derivatives of log Z per site. A term with n bonds and r factors of t has
# K^(n+r), and derivative m has m more powers that belong to the field.
derivatives = []
for a in range(1, 10):
    series = {f"chi{m}": {} for m in (2, 4)}
    for t in range(19):
        model, _ = z_model(a, t)
        calc = ex.renormalized_high_temperature(model, order=19, field_order=4, arithmetic="rational")
        calc.add_observable("z", glc.spin("z"))
        result = calc.run(threads=8)
        for m in (2, 4):
            series[f"chi{m}"][t] = [str(c) for c in result.field_derivative("z", m).coefficients[m:]]
    derivatives.append({"a": a, **series})

# <z_0 z_r> for one r = (x, y, w) out of each set related by cubic symmetry, up to five bonds away.
# On this lattice x, y and w are all even or all odd, and the largest is the number of bonds.
# Nearer pairs have longer polynomials and need more values of a and t.
settings = {1: (9, 4, 5), 2: (7, 4, 3), 3: (8, 4, 3), 4: (6, 2, 1), 5: (6, 2, 1)}
pairs = []
for x, y, w in combinations_with_replacement(range(6), 3):
    if w == 0 or (w - x) % 2 or (w - y) % 2:
        continue
    order, number_of_a, number_of_t = settings[w]
    for a in range(1, number_of_a + 1):
        series = {}
        for t in range(1, number_of_t + 1):
            model, bonds = z_model(a, t)
            # A link without exchange marks the pair when it is not a bond.
            link = bonds[0] if w == 1 else model.add_exchange(site, site, [(y+w)//2, (x+w)//2, (x+y)//2], 0)
            calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
            calc.add_observable("zz", glc.bond_operator(link.bond, zz))
            series[t] = [str(c) for c in calc.run().expectation("zz").coefficients]
        pairs.append({"r": [x, y, w], "a": a, "zz": series})

with open("result.json", "w") as f:
    json.dump({"derivatives": derivatives, "pairs": pairs}, f)
