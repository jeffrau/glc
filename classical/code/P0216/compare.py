"""Compare with Campostrini, Pelissetto, Rossi and Vicari, Phys. Rev. E 57, 184 (1998),
Table VII and Appendix C, Eqs. (C3), (C4) and (C6)-(C9).

With G(x) = <s_0·s_x> the paper prints, as series in β,
    χ = Σ_x G(x) and m_2 = Σ_x |x|² G(x) on the diamond lattice, with neighbours one unit apart,
    G⁻¹(x) on the simple cubic lattice, defined by Σ_y G⁻¹(y) G(x-y) = δ_{x,0}.
G(x) is N times the correlation of one component.
In reference.csv "dia2" is the diamond lattice with N = 2, and "cube2r110" is G⁻¹(1,1,0) for N = 2.
"""
import csv
import json
from collections import defaultdict
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for N, diamond in result["diamond"].items():
    series[f"dia{N}", "chi"] = [int(N) * Fraction(c) for c in diamond["sum"]]
    # Neighbours are √3 apart in the calculation.
    m2 = [0]*len(diamond["pairs"][0][1])
    for x, correlation in diamond["pairs"]:
        for n, c in enumerate(correlation):
            m2[n] += int(N) * sum(a*a for a in x)/3 * c
    series[f"dia{N}", "mu2"] = m2

for N, pairs in result["cubic"].items():
    # The coefficient of βⁿ in G(x), as G[n][x]. The calculated series is in powers of Nβ.
    G = [{tuple(x): int(N)**(n+1) * series_x[n] for x, series_x in pairs if series_x[n]}
         for n in range(len(pairs[0][1]))]
    # G = δ_{x,0} at β = 0, so the coefficient of βⁿ in G⁻¹ follows from the lower ones.
    inverse = [{(0, 0, 0): 1.0}]
    for n in range(1, len(G)):
        total = defaultdict(float)
        for k in range(1, n+1):
            for (a, b, c), g in G[k].items():
                for (d, e, f), h in inverse[n-k].items():
                    total[a+d, b+e, c+f] -= g*h
        inverse.append(total)
    for x in [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 0)]:
        series["cube{}r{}{}{}".format(N, *x), "inverse"] = [term.get(x, 0.0) for term in inverse]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
