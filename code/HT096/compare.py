"""Compare with Pirnie, Wood and Eve, Mol. Phys. 11, 551 (1966), Appendices I and II.

The susceptibility per spin, in units of g²μ_B² and with X = S(S+1), is
    χ = (X/3kT) Σ a_n(X, α) (J1/kT)ⁿ,  α = J2/J1,
and in the same way with a'_n for the staggered susceptibilities. Eq. (8) for these has X/2 in
place of X/3, which fits neither the Curie law nor the paper's a'_0 = 1. The tables give a_n and
a'_n as polynomials in X and α. reference.csv has the coefficient of αᵖ, called a_p there, at
X = 3/4.

One value differs, by -12: the coefficient of α⁴ in a'_6 for type II. GLC at spins 1, 3/2 and 5/2
places the error in the X⁴ entry of that row on p. 575. It is printed as +994 944 and should be
-2 230 656. The last lines below test this at α = 1.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(points):
    """Coefficients of the polynomial through the points (x, y), lowest power first."""
    total = [0]*len(points)
    for xi, yi in points:
        term = [yi]
        for xj, _ in points:
            if xj != xi:  # Multiply by (x - xj)/(xi - xj).
                term = [(a - xj*b)/(xi - xj) for a, b in zip([0] + term, term + [0])]
        total = [t + c for t, c in zip(total, term)]
    return total

other_spins = result.pop("bcc II, other spins")
a = {}
for name, runs in result.items():
    for n in range(1, 7):
        points = []
        for run in runs:
            chi = [Fraction(c) for c in run["chi"]]
            # χ is in powers of 1/kT and starts with the Curie law, chi[1].
            points.append((Fraction(run["J2"], run["J1"]), chi[n+1]/chi[1]/run["J1"]**n))
        a[name, n] = polynomial(points)

for row in reference:
    p = int(row["observable"].removeprefix("a_"))
    calculated = a[row["model"], int(row["power"])][p]
    if row["model"] in ("bcc I", "bcc II"):  # These are floating point. The others are exact.
        calculated = float(calculated)
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
# a'_6 for type II as printed on p. 575: rows α⁰ to α⁶, columns X⁰ to X⁵, times 2X/127575.
table = [[-19872, 642384, -2750160, -764848, 3696896, -3687424],
         [0, 35856, -1520064, -184128, 3214848, 0],
         [0, 301536, -6981480, 9465792, 20428800, -21444864],
         [0, 160704, 862416, -1943424, -2876160, 0],
         [0, 208224, -3154032, 10212288, 994944, -53266944],
         [0, 0, 0, 0, 0, 0],
         [-3726, 76140, 50778, 4618572, -33384288, 83019648]]
for run in other_spins:
    X = run["spin"]*(run["spin"] + 1)
    printed = 2*X/127575 * sum(c*X**i for row in table for i, c in enumerate(row))
    corrected = printed + 2*X/127575 * (-2230656 - 994944)*X**4
    print(f"spin {run['spin']}: GLC {run['chi'][7]/run['chi'][1]:.3f}  printed {printed:.3f}  corrected {corrected:.3f}")
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
