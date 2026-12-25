"""Campostrini, Pelissetto, Rossi and Vicari, Phys. Rev. E 60, 3526 (1999), Tables XVII–XIX and Eq. (A14).

Scalar field φ on the simple cubic lattice, Eqs. (1.2) and (1.3),
    H = -β Σ_<ij> φ_i φ_j + Σ_i V(φ_i²),  V(φ²) = φ² + λ4 (φ² - 1)² + λ6 (φ² - 1)³,
the spin-1 model with V = D s², Eq. (1.4), and the ordinary Ising model. The paper expands the
susceptibility, higher field derivatives and moments of <φ_0 φ_r> in powers of β at fixed V.

GLC has no spin with the weight exp(-V). But V enters each coefficient only through the averages
<φ²ᵏ> on a free site, and the polynomial in these averages is the same for every V. It can be found
from other spins. The z component of a unit vector is uniform between -1 and 1. The model
    H = -Σ_<ij> z_i z_j - t Σ_i z_i²ᵃ
at inverse temperature β gives it the weight exp(βt z²ᵃ), and different a and t give different
averages. compare.py finds the polynomials and inserts the averages for V.
"""
import json
from itertools import combinations_with_replacement
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
site = cell.add_site([0, 0, 0])
z = glc.spin_components()[2]
zz = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]

def z_model(a, t):
    model = glc.model(cell, spin=glc.classical_heisenberg())
    bonds = model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
    model.set_onsite(site, -t*z**(2*a))
    return model, bonds

# Field derivatives 2, 4, ..., 10 of log Z per site. A term with n bonds and r factors of t has
# β^(n+r), and derivative 2j has 2j more powers that belong to the field.
derivatives = []
for a in range(1, 10):
    series = {f"chi{m}": {} for m in (2, 4, 6, 8, 10)}
    for t in range(19):
        model, _ = z_model(a, t)
        calc = ex.renormalized_high_temperature(model, order=19, field_order=10, arithmetic="rational")
        calc.add_observable("z", glc.spin("z"))
        result = calc.run(threads=8)
        for m in (2, 4, 6, 8, 10):
            series[f"chi{m}"][t] = [str(c) for c in result.field_derivative("z", m).coefficients[m:]]
    derivatives.append({"a": a, **series})

# <z_0 z_r> for one r = (x, y, w) out of each set related by cubic symmetry, up to six bonds away.
# Nearer pairs have longer polynomials and need more values of a and t.
settings = {1: (9, 4, 5), 2: (10, 4, 5), 3: (8, 4, 3), 4: (9, 4, 3), 5: (6, 2, 1), 6: (7, 2, 1)}
pairs = []
for r in combinations_with_replacement(range(7), 3):
    distance = sum(r)
    if distance not in settings:
        continue
    order, number_of_a, number_of_t = settings[distance]
    for a in range(1, number_of_a + 1):
        series = {}
        for t in range(1, number_of_t + 1):
            model, bonds = z_model(a, t)
            # A link without exchange marks the pair when it is not a bond.
            link = bonds[0] if distance == 1 else model.add_exchange(site, site, r, 0)
            calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
            calc.add_observable("zz", glc.bond_operator(link.bond, zz))
            series[t] = [str(c) for c in calc.run().expectation("zz").coefficients]
        pairs.append({"r": r, "a": a, "zz": series})

# Fourth derivative of the ordinary Ising model through β¹⁸, plus four powers for the field.
# There are more than the default limit of 100,000 blocks, and the run may use 8 GB of memory.
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)
calc = ex.renormalized_high_temperature(model, order=23, field_order=4, arithmetic="rational",
                                        limits={"max_clusters": 1_000_000,
                                                "max_support_workspace_bytes": 8 << 30})
calc.add_observable("s", glc.spin("z"))
ising = calc.run(threads=8).field_derivative("s", 4).coefficients[4:]

with open("result.json", "w") as f:
    json.dump({"derivatives": derivatives, "pairs": pairs, "Ising chi4": [str(c) for c in ising]}, f)
