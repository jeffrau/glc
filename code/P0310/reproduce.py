"""Tsuboi, J. Phys. A 36, 1493 (2003). The sl(n) Uimin-Sutherland chain, Eqs. (2.1) and (2.2),

    H = J Σ_i P_{i,i+1} - Σ_i μ_{a(i)},
where each site has a state a = 1, ..., n, P exchanges the states of two neighbours and μ_a are
chemical potentials. The chemical potentials are treated exactly at each temperature and the
series is in powers of J/T. The Boltzmann constant is 1.
"""
import csv
import json
import numpy as np
import glc

def chain(potentials, order, temperatures):
    n = len(potentials)
    unit = {f"{a}{b}": np.outer(np.eye(n)[a], np.eye(n)[b]) for a in range(n) for b in range(n)}   # |a><b|
    model = glc.model()
    site = model.add_local(np.diag(potentials)*-1, unit, physical_spins=1)
    for a in range(n):      # P = Σ_ab |a><b| ⊗ |b><a|, and J = 1
        for b in range(n):
            model.add_product(site, f"{a}{b}", site, f"{b}{a}", [1])
    return glc.experimental.strong_coupling(model, order=order, temperatures=temperatures).run()

# Eqs. (5.6)-(5.8), the coefficients of the free energy through third order
data = {"potentials": [[0.7, -0.7], [0.7, 0, -0.7], [0.7, 0.2, -0.3, -0.6]], "temperatures": [0.5, 1, 2]}
data["log Z"] = [chain(mu, 3, data["temperatures"]).log_partition().coefficients for mu in data["potentials"]]

# Fig. 4, the specific heat of sl(3) through eighth order for J = 1 and μ = (h, 0, -h), at the
# temperatures of the points read from the figure
data["specific heat"] = {}
for h in (0, 2, 4):
    with open("reference.csv") as f:
        points = [row["x"] for row in csv.DictReader(f) if row["curve"] == f"h = {h}"]
    result = chain([h, 0, -h], 8, [float(T) for T in points])
    data["specific heat"][f"h = {h}"] = dict(zip(points, result.heat_capacity().evaluate(1)))

with open("result.json", "w") as f:
    json.dump(data, f)
