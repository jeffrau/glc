"""Batchelor, Guan, Oelkers and Foerster, J. Stat. Mech. (2004) P10017. Spin-1 and spin-3/2 chains,

    H = J Σ_j P_{j,j+1} + D Σ_j X_j - h Σ_j Sᶻ_j,  h = μ_B g H.
P exchanges the states of two neighbouring sites. For spin 1 it equals
S_i·S_j + (S_i·S_j)² - 1, Eqs. (3) and (4). The single-ion term X is
    spin 1             (Sᶻ)²
    spin 3/2, model 1  (Sᶻ + 3/2)(Sᶻ - 3/2)(Sᶻ + 1/2)   P⁺ in Eq. (57)
    spin 3/2, model 2  (Sᶻ)²                            P⁻ in Eq. (57)
The paper expands the free energy in J/T at fixed D/T and h/T. Here ln Z per site is
calculated at a set of small J, and compare.py extracts the powers.

In the energy of Eq. (6) the exchange term is zero when Sᶻ is the same on every site, so J P
becomes J (P - 1). The onsite energies are those of Eq. (29) for spin 1 and Eqs. (60) and (61)
for spin 3/2, which leave out the constant D S² of (Sᶻ)².
"""
import json
import numpy as np
import glc

D, h = 1/2, 1/4
temperatures = [1, 2]
couplings = 0.11*np.polynomial.chebyshev.chebpts1(14)  # J between -0.11 and 0.11

# Onsite energies for Sᶻ = S, S - 1, ..., -S.
m = np.array([1, 0, -1])
n = np.array([3/2, 1/2, -1/2, -3/2])
energies = {
    "spin1": D*(m**2 - 1) - h*m,
    "plus": D*(n + 3/2)*(n - 3/2)*(n + 1/2) - h*n,
    "minus": D*(n**2 - 9/4) - h*n,
}

data = {}
for name, levels in energies.items():
    d = len(levels)
    # |a><b| on one site. P is the sum of |a><b| ⊗ |b><a| over all a and b.
    one = np.eye(d)
    operators = {f"{a}{b}": np.outer(one[a], one[b]).tolist() for a in range(d) for b in range(d)}
    operators["I"] = one.tolist()
    log_Z = []
    for J in couplings.tolist():
        model = glc.model()  # a chain
        site = model.add_local(np.diag(levels).tolist(), operators)
        for a in range(d):
            for b in range(d):
                model.add_product(site, f"{a}{b}", site, f"{b}{a}", [1], J)
        model.add_product(site, "I", site, "I", [1], -J)
        # A term in Jⁿ involves at most n + 1 neighbouring sites. The paper stops at J³.
        calc = glc.nlce(model, expansion=glc.cells(), order=4, temperatures=temperatures)
        log_Z.append(calc.run().log_partition(per="cell").at_order(4))
    data[name] = {"J": couplings.tolist(), "log Z": log_Z}

with open("result.json", "w") as f:
    json.dump(data, f)
