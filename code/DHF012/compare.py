"""Compare with Zheng, Gelfand, Singh, Oitmaa and Hamer, Phys. Rev. B 55, 11377 (1997).

  dimer, energy_per_site        E0/J1' per spin in powers of J1/J1' = 1/λ, Eq. (10)
  plaquette_γ, triplet          Δ_t(π, π)/J1 in powers of λ, Table III
  plaquette_γ, singlet          Δ_s(0, 0)/J1 in powers of λ, Table IV
  table_I and table_II, a_n     a_{n,m} in χ = β Σ_{n,m} a_{n,m} yⁿ βᵐ with J1 = 1. The power is m.
                                y = J1'/J1 in Table I and y = J2/J1 in Table II
The mixed terms 0 < n < m of the susceptibility are compared through m = 10 and m = 7. The
entry of Table I that lacks its index n is left out.

Table V gives the triplet energy of the dimer expansion as a single cosine series. The cell has
two dimers at right angles, so there are two bands,
    E = M ± √(O² + D²).
M and D are half the sum and half the difference of the energies of a triplet that stays on one
or the other orientation, and O comes from the hops between them. The terms of Table V with even
n + m are M and those with odd n + m are O, which gives E = M + O. D is missing. It starts at
third order. It vanishes on the first two legs of Fig. 14, but not inside the diagonal from (π, π)
to (0, 0). The last lines printed test this at 36 momenta along the path of Fig. 14.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {("dimer", "energy_per_site"): result["dimer"]["energy"]}
for gamma, gaps in result["plaquette"].items():
    for name, gap in gaps.items():
        series[f"plaquette_{gamma}", name] = gap

def polynomial(points):
    """Exact coefficients of the polynomial of lowest degree through the points (x, y)."""
    total = [0]*len(points)
    for x, y in points:
        term = [y]
        for z, _ in points:
            if z != x:  # multiply by (t - z)/(x - z)
                term = [(a - z*b)/(x - z) for a, b in zip([0] + term, term + [0])]
        total = [a + b for a, b in zip(total, term)]
    return total

# With couplings A and B the coefficient of β^(m+1) in χ is A^m Σ_n a_{n,m} (B/A)ⁿ.
for table, runs in result["chi"].items():
    chi = {(run["A"], run["B"]): [Fraction(x) for x in run["chi"]] for run in runs}
    for m in range(len(chi[1, 0]) - 1):
        points = [(Fraction(B, A), x[m+1]/A**m) for (A, B), x in chi.items() if A and len(x) > m + 1]
        if len(points) > m:
            terms = dict(enumerate(polynomial(points[:m+1])))
        else:  # beyond the mixed terms, from A = 0 and B = 0
            terms = {0: chi[1, 0][m+1], m: chi[0, 1][m+1]}
        for n, a in terms.items():
            series.setdefault((table, f"a_{n}"), {})[m] = float(a)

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

# Table V. Its term (k, n, m) is a (cos nqx cos mqy + cos mqx cos nqy)/2 in (J1/J1')^k.
with open("table-V.csv") as f:
    table_V = [[float(x) for x in row.values()] for row in csv.DictReader(f)]
one_band = mean = 0
for (qx, qy), bands in zip(result["dimer"]["path"], result["dimer"]["bands"]):
    lower, upper = np.array(bands[0]), np.array(bands[-1])
    M, O, error = np.zeros(8), np.zeros(8), np.full(8, 2e-12)
    for k, n, m, a, tolerance in table_V:
        wave = (np.cos(n*qx)*np.cos(m*qy) + np.cos(m*qx)*np.cos(n*qy))/2
        (O if (n + m) % 2 else M)[int(k)] += a*wave
        error[int(k)] += tolerance*abs(wave)
    one_band += any(np.all(abs(band - M - O) <= error) for band in (lower, upper))
    mean += np.all(abs((lower + upper)/2 - M) <= error)
print("Table V is one of the two bands at", one_band, "of", len(result["dimer"]["path"]), "momenta")
print("Its terms with even n + m are the mean of the two bands at", mean)
