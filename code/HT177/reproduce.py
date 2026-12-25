"""Batchelor et al., Phys. Rev. Lett. 91, 217202 (2003). Integrable SU(4) spin ladder.

    H = (J∥/γ) Σ_j (S_j·S_{j+1} + T_j·T_{j+1} + 4 (S_j·S_{j+1})(T_j·T_{j+1}))
        + J⊥ Σ_j S_j·T_j - μ_B g H Σ_j (Sᶻ_j + Tᶻ_j),  Eq. (1),
where S_j and T_j are the two spins 1/2 on rung j. The paper expands the free energy in
J∥/(γT) at fixed J⊥/T. Here log Z and the zero-field susceptibility are calculated for several
values of J∥, and compare.py fits a polynomial to them. The sum over linked clusters of up to
n rungs is exact to order n - 1 in J∥, since n rungs are joined by at least n - 1 leg terms. For a
cluster, log Z contains all powers of J∥, so the fits need many more values than the order compared.

Energies are in units of J⊥ and the leg coupling is j = J∥/(γJ⊥).
"""
import csv
import json
import numpy as np
from numpy.polynomial.chebyshev import chebpts1
import glc

def ladder(j, h):
    """The ladder with leg coupling j in a field h = μ_B g H/J⊥, with one site for each rung."""
    # A rung is in one of the triplets Sᶻ = 1, 0, -1, or in the singlet, which lies 1 lower.
    # As in Eq. (5), the triplet energy is 0 instead of the 1/4 of S·T.
    model = glc.model()
    operators = {f"{a}{b}": [[int((a, b) == (m, n)) for n in range(4)] for m in range(4)]
                 for a in range(4) for b in range(4)}  # |a><b|
    operators |= {"1": np.eye(4).tolist(), "Sz": np.diag([1, 0, -1, 0]).tolist()}
    rung = model.add_local(np.diag([-h, 0, h, -1]).tolist(), operators)

    # The leg term of Eq. (1) is P - 1/4, where P exchanges the states of two rungs. The free
    # energy in Eq. (5) belongs to P - 1 instead. The constant has no physical effect.
    for a in range(4):
        for b in range(4):
            model.add_product(rung, f"{a}{b}", rung, f"{b}{a}", [1], j)
    model.add_product(rung, "1", rung, "1", [1], -j)
    return model, rung

data = {"free energy": [], "Fig. 3": []}

# Eq. (5), which is of second order in J∥, in zero field and in a field.
for h in [0, 0.75]:
    for j in 0.20*chebpts1(24):
        model, rung = ladder(j, h)
        result = glc.nlce(model, expansion=glc.cells(), order=3, temperatures=[0.5, 1, 2]).run()
        data["free energy"].append({"h": h, "j": j,
                                    "log_partition": result.log_partition(per="cell").at_order(3)})

# Fig. 3, of fifth order in J∥, at the temperatures (K) read from the curve. J⊥ is 13.5 K.
with open("reference.csv") as f:
    T = sorted(float(row["x"]) for row in csv.DictReader(f) if row["observable"] == "chi")
for j in 0.115*chebpts1(18):
    model, rung = ladder(j, 0)
    calc = glc.nlce(model, expansion=glc.cells(), order=6, temperatures=[t/13.5 for t in T])
    calc.add_observable("Sz", glc.operator(rung, "Sz"))
    result = calc.run(threads=8)
    data["Fig. 3"].append({"j": j, "susceptibility": result.susceptibility("Sz", per="cell").at_order(6)})

with open("result.json", "w") as f:
    json.dump(data, f)
