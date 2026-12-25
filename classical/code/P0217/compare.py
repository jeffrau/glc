"""Compare with Stanley, Phys. Rev. 158, 537 (1967), Appendix B.

The paper prints the coefficients ζ_n of
    F²(q) = Σ_ij g_i f_i g_j f_j <S_i·S_j> sin(qr)/(qr) = Σ_n ζ_n (J_AB S_A S_B / kT)ⁿ
for one primitive cell, two A and four B sites. Each ζ_n is a sum over pair type
(A², AB or B²), distance r = a√m and power of U. For example "abr27u1" is the
coefficient of A B U with m = 27.
"""
import csv
import json
from collections import defaultdict
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

lattice = np.array([[0, 4, 4], [4, 0, 4], [4, 4, 0]])
position = np.array([[1, 1, 1], [-1, -1, -1], [4, 4, 4], [4, 6, 6], [6, 4, 6], [6, 6, 4]])
U = [float(u) for u in result]

# Sum <S_i·S_j> = 3 <Sᶻ_i Sᶻ_j> over all pairs of the same type and distance.
total = defaultdict(lambda: np.zeros(len(U)))
for k, pairs in enumerate(result.values()):
    for i, j, shift, series in pairs:
        r = position[j] - position[i] + shift @ lattice
        sites = 2 if i < 2 else 4  # two equivalent A sites, four B sites
        kind = "".join(sorted("a" if s < 2 else "b" for s in (i, j)))
        for n, c in enumerate(series):
            total[kind, r @ r, n][k] += 3 * sites * c

for row in reference:
    kind, rest = row["model"].split("r")
    m, power_of_U = map(int, rest.split("u"))
    n = int(row["power"])
    # Order n contains powers of U up to n.
    polynomial = np.polynomial.polynomial.polyfit(U, total[kind, m, n], n)
    calculated = polynomial[power_of_U]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
