"""Batchelor, Guan, Oelkers and Tsuboi, Adv. Phys. 56, 465 (2007). Two integrable ladders,

    H = J∥ Σ_j P_{j,j+1} + J⊥ Σ_j S_j·T_j - h Σ_j (Sᶻ_j + Tᶻ_j),  h = μ_B g H,
where S_j and T_j are the two spins of rung j and P exchanges the states of two rungs.
    rung   both spins 1/2, Eq. (3), here with J⊥ = 1 and h = 3/4
    mixed  spin 1 and spin 1/2, Eq. (13), here with J⊥ = 1 and h = 0
The leg term of the first ladder, Eq. (4), is S·S + T·T + 4 (S·S)(T·T) = P - 1/4. That of the
second, Eq. (14), is P. The paper expands the free energy in J∥/T at fixed J⊥/T and h/T. Here
ln Z per rung is calculated at a set of small J∥, and compare.py extracts the powers.

In the energy of Eq. (10) the leg term is zero when all rungs are in the same state, so J∥ P
becomes J∥ (P - 1). The rung energies are measured from the triplet or the quartet at h = 0.
"""
import json
import numpy as np
import glc

temperatures = [1, 2]
couplings = 0.11*np.polynomial.chebyshev.chebpts1(14)  # J∥ between -0.11 and 0.11

ladders = {
    # Triplet with Sᶻ + Tᶻ = 1, 0, -1, then the singlet at -J⊥. Paper to (J∥/T)⁵.
    "rung": ([-3/4, 0, 3/4, -1], 5),
    # Two doublet states at -(3/2) J⊥ and four quartet states at zero, Eq. (137). Paper to (J∥/T)³.
    "mixed": ([-3/2, -3/2, 0, 0, 0, 0], 3),
}

data = {}
for name, (energies, order) in ladders.items():
    d = len(energies)
    # |a><b| on one rung. P is the sum of |a><b| ⊗ |b><a| over all a and b.
    one = np.eye(d)
    operators = {f"{a}{b}": np.outer(one[a], one[b]).tolist() for a in range(d) for b in range(d)}
    operators["I"] = one.tolist()
    log_Z = []
    for J in couplings.tolist():
        model = glc.model()  # a chain of rungs
        rung = model.add_local(np.diag(energies).tolist(), operators)
        for a in range(d):
            for b in range(d):
                model.add_product(rung, f"{a}{b}", rung, f"{b}{a}", [1], J)
        model.add_product(rung, "I", rung, "I", [1], -J)
        # A term in J∥ⁿ involves at most n + 1 neighbouring rungs.
        calc = glc.nlce(model, expansion=glc.cells(), order=order + 1, temperatures=temperatures)
        log_Z.append(calc.run(threads=8).log_partition(per="cell").at_order(order + 1))
    data[name] = {"J": couplings.tolist(), "log Z": log_Z}

with open("result.json", "w") as f:
    json.dump(data, f)
