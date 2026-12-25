"""Compare with El Mendili and Zhitomirsky, arXiv:2611.08349v1 (2026).

The paper gives the energy of n magnons on one site in closed form for any spin S, anisotropy D
and number z of neighbours, with J = 1. A site has the same hopping t to all z neighbours, so
    ε_n(k) = (energy on the site) + z t γ_k,  γ_k = (1/z) Σ_ρ exp(ik·ρ).
Each row is the paper's formula for one S and D (first column) and one power of λ.
    one, one gamma    n = 1, Eq. (6), the two terms in order
    pair, pair gamma  n = 2, Eqs. (32) and (36)-(38) for D > 0, with the third order of Eq. (45)
                      for S = 1 on the triangular lattice, and Eqs. (46) and (47) for D < 0
    local, motion     n = 3 and 4 on the chain at D = 2, Eqs. (32) and (36)-(38). The paper gives
                      the energy on the site to second order and t only at order n.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for run in result:
    S, n = Fraction(run["S"]), run["n"]
    if n <= 2:
        model = f"z{run['z']} S{S} D{run['D']}"
        site, motion = [("one", "one gamma"), ("pair", "pair gamma")][n-1]
    else:
        model, site, motion = f"S{S} n{n}", "local", "motion"
    series[model, site] = run["onsite"]
    series[model, motion] = [run["z"]*t for t in run["hop"]]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
