"""Compare with Oitmaa and Coombs, J. Phys. C 14, 143 (1981), Tables 1, 2 and 4.

  b  (model lattice,S)     Table 4. Coefficients of (J/Δ)ⁿ in Δχ/2 at zero temperature.
  a  (model lattice,S,βΔ)  Table 2. Coefficients of (βJ)ⁿ in kTχ, Eqs. (12) and (13).
  f  (model lattice,S,βΔ)  Table 1. The same coefficients, for S = 1, from the printed
                           functions χ_n(τ) with τ = βΔ/2S.
Table 1 gives the numbers P_jm in
    χ_n(τ) = (e^τ + 1 + e^-τ)^-(n+1) Σ_jm P_jm τʲ exp(mτ)
for m ≥ 0. Negative m follow from P_j,-m = (-1)^(n+j+1) P_jm. In reference.csv, `printed` has
one list for each j, with m descending from n+1 for j = 0 and from n for j > 0.
"""
import csv
import json
from itertools import product
from math import exp
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for model, chi in result["ground state"].items():
    series[model] = np.array(chi)/2

# The coefficient of Jⁿ is complete on clusters of n+1 sites, so clusters of up to n sites give
# a₀ to a_(n-1). They also give a_n except for the clusters of n+1 sites joined by n bonds.
# Such a cluster is a tree with one factor J on each bond. Each site needs an even number of
# factors Sᶻ, so the two factors h sit on the only two ends, and the tree is an open chain. Its
# contribution is a product of n+1 single-site susceptibilities, a₀^(n+1). Counting the chains
# from either end gives the number of self-avoiding walks of n steps on the lattice.
distance_squared = {"sc": 1, "bcc": 3, "fcc": 2}  # of nearest neighbours
for model, data in result["thermal"].items():
    lattice, n = model.split(",")[0], data["sites"]
    steps = [step for step in product([-1, 0, 1], repeat=3)
             if np.dot(step, step) == distance_squared[lattice]]
    walks = [[(0, 0, 0)]]
    for _ in range(n):
        walks = [walk + [new] for walk in walks for step in steps
                 if (new := tuple(np.add(walk[-1], step).tolist())) not in walk]
    for beta, chi in zip(result["beta"], np.transpose(data["chi"])):
        # The polynomial through all the points.
        fit = Chebyshev.fit(data["J"], chi/beta, len(chi) - 1).convert(kind=Polynomial).coef
        a = fit[:n+1] / float(beta)**np.arange(n + 1)
        a[n] += len(walks) * a[0]**(n + 1)
        series[f"{model},{beta}"] = a

for row in reference:
    n = int(row["power"])
    calculated = series[row["model"]][n]
    published = float(row["source"])
    if row["observable"] == "f":
        # a_n = 2χ_n/(βΔ)^(n+1) from the printed numbers, which is also the value in `source`.
        beta = int(row["model"].split(",")[2])
        tau, published = beta/2, 0
        for j, numbers in enumerate(json.loads(row["printed"])):
            for i, P in enumerate(numbers):
                m = (n + 1 if j == 0 else n) - i
                published += P * tau**j * exp(m*tau)
                if m > 0:
                    published += (-1)**(n + j + 1) * P * tau**j * exp(-m*tau)
        published *= 2 / (beta*(exp(tau) + 1 + exp(-tau)))**(n + 1)
    residual = calculated - published
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
