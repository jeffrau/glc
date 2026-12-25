"""Batchelor, Guan and Oelkers, Phys. Rev. B 70, 184408 (2004), Eq. (1). Spin-1 chain,

    H = J Σ_j [S_j·S_{j+1} + (S_j·S_{j+1})²] + D Σ_j (Sᶻ_j)² + E Σ_j [(Sˣ_j)² - (Sʸ_j)²]
        - h Σ_j Sᶻ_j,  h = μ_B g H.
For a field along x, as in Eqs. (11) and (12), the last term is -h Σ_j Sˣ_j. The paper expands
the free energy in J/T at fixed D/T, E/T and h/T. Here ln Z per site is calculated at a set of
small J, and compare.py extracts the powers.

For spin 1, S_i·S_j + (S_i·S_j)² = 1 + P, where P exchanges the states of the two sites.
As in the energy of Eq. (2), zero energy is the state with every spin up, without a field.
The terms used are therefore J (P - 1) and D [(Sᶻ)² - 1].
"""
import json
import numpy as np
import glc

D, E, h = 1, 1/4, 1/2
temperatures = [1, 2]
couplings = 0.11*np.polynomial.chebyshev.chebpts1(14)  # J between -0.11 and 0.11

# Spin 1 in the basis Sᶻ = 1, 0, -1.
Sz = np.diag([1, 0, -1])
Sx = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])/np.sqrt(2)
one = np.eye(3)
anisotropy = D*(Sz@Sz - one) + E*(2*Sx@Sx + Sz@Sz - 2*one)  # (Sʸ)² = 2 - (Sˣ)² - (Sᶻ)²

# |a><b| on one site. P is the sum of |a><b| ⊗ |b><a| over all a and b.
operators = {f"{a}{b}": np.outer(one[a], one[b]).tolist() for a in range(3) for b in range(3)}
operators["I"] = one.tolist()

data = {}
for name, field in [("parallel", h*Sz), ("transverse", h*Sx)]:
    site_terms = (anisotropy - field).tolist()
    log_Z = []
    for J in couplings.tolist():
        model = glc.model()  # a chain
        site = model.add_local(site_terms, operators)
        for a in range(3):
            for b in range(3):
                model.add_product(site, f"{a}{b}", site, f"{b}{a}", [1], J)
        model.add_product(site, "I", site, "I", [1], -J)
        # A term in Jⁿ involves at most n + 1 neighbouring sites. The paper stops at J³.
        calc = glc.nlce(model, expansion=glc.cells(), order=4, temperatures=temperatures)
        log_Z.append(calc.run().log_partition(per="cell").at_order(4))
    data[name] = {"J": couplings.tolist(), "log Z": log_Z}

with open("result.json", "w") as f:
    json.dump(data, f)
