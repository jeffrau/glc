"""Compare with Betts and Grundke, Can. J. Phys. 58, 1651 (1980), Eqs. [2.2]-[2.5] and Table 1.

The paper gives the first- and second-neighbour correlations and the moments
    μ_k = Σ_r rᵏ <σˣ_0 σˣ_r>,  k = 2 and 4,
in powers of K, with the edge of the cube as the unit of length.
Each spin has z first neighbours, so the energy per spin is -(z/2) J <σˣ_0 σˣ_1>. This gives
the first-neighbour correlation to higher order than the correlations themselves.

The three mismatches look like misprints: 6 997.0875 for 6 797.0875 in e_5⁽⁴⁾ on the sc lattice,
17 495.128 for 17 459.128 on the bcc lattice, and 60.260889 for 60.260880 in Eq. [2.4]. For the
last, ln Z in Table I of Dekeyser and Rogiers, Physica A 81, 72 (1975), also leads to 60.260880.
"""
import csv
import json
from fractions import Fraction
from math import fsum

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for lattice, z, second_r2 in [("sc", 6, 2), ("bcc", 8, 1)]:
    run = result[lattice]
    series[lattice, "first"] = [-Fraction(2, z)*Fraction(e) for e in run["energy"]]

    terms = []  # (r², correlation) for every r
    for (a, b, c), correlation in run["correlations"]:
        # r = a a₁ + b a₂ + c a₃ with the primitive vectors of reproduce.py.
        if lattice == "sc":
            r2 = a*a + b*b + c*c
        else:  # The cube has edge 2 there, so divide r² by 4.
            r2 = ((-a+b+c)**2 + (a-b+c)**2 + (a+b-c)**2)/4
        terms.append((r2, correlation))
        if r2 == second_r2:
            series[lattice, "second"] = correlation  # the same for all second neighbours

    # Moments of several hundred correlations. fsum adds them without rounding errors.
    for observable, k in [("r2", 2), ("r4", 4)]:
        series[lattice, observable] = [fsum(r2**(k//2) * correlation[n] for r2, correlation in terms)
                                       for n in range(len(correlation))]

for row in reference:
    calculated = float(series[row["model"], row["observable"]][int(row["power"])])
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
