"""Compare with Domb, J. Phys. C 4, L325 (1971), Eqs. (3)-(5), (9) and (10).

The paper writes the averaged ln Z per lattice site as a sum over clusters of flipped spins, measured
from the state with all spins up. With f = exp(4βJ) - 1 and μ = exp(-2βmH), its first two terms are
    Σ_r [r] ln{1 + μ(1+f)^((r-q)/2)},  Eqs. (3) and (9),
and the corresponding sum over neighbouring pairs, Eq. (10). Here [r] is the probability that a site is
magnetic and that r of its q neighbours are not. (Eqs. (4) and (5) print the number of arrangements
around a pair without their probabilities.) These two terms give the full coefficients of
    f⁰ and f¹ at any μ    ("log", for p1 = 0.3 and 0.7 and μ = 1, 1/2 and 1/3),
    μ f² and μ² f²        ("linear" and "quadratic").
The paper prints no numbers. reference.csv holds the values worked out from the equations at p1 = 0.3
and 0.7. The coefficient of μ f², for example, is
p1 <k(k+2)>/8, averaged over the number k = q - r of magnetic neighbours.

GLC gives ln Z = a0 + a1 K + a2 K² per site without dilution. A term that involves v different sites
is multiplied by p1ᵛ, the probability that all of them are magnetic.
"""
import csv
import json
from fractions import Fraction
from math import log

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for lattice, runs in result.items():
    a = {int(r): coefficients for r, coefficients in runs.items()}  # μ = 1/r

    # Free spins have the mean m = (r-1)/(r+1). In these terms
    #     a1 = L m²                       L bonds per site,
    #     a2 = B (1 - m⁴) + W (m² - m⁴)   one bond used twice, and two bonds that share a site.
    # Bonds without a common site cancel. r = 1 has m = 0 and r = 2 has m = 1/3.
    L = 9*a[2][1]
    B = a[1][2]
    W = (a[2][2] - B*(1 - 1/81)) / (1/9 - 1/81)
    # r = 3, with m = 1/2, tests this dependence on the field.
    assert abs(a[3][1] - L/4) < 1e-11
    assert abs(a[3][2] - B*(1 - 1/16) - W*(1/4 - 1/16)) < 1e-11

    for p, label in [(0.3, "p3"), (0.7, "p7")]:
        # Measured from the state with all spins up, a0 loses ln r and a1 loses L.
        # K = ln(1+f)/4 = f/4 - f²/8 + ...
        for r in a:
            series[f"{lattice}r{r}{label}", "log"] = [p*(a[r][0] - log(r)), p**2*(a[r][1] - L)/4]

        # The coefficient of f² is a2/16 - (a1 - L)/8 with the powers of p1. Use m = (1-μ)/(1+μ), so
        #     m² = 1 - 4μ + 8μ² - ...,   m⁴ = 1 - 8μ + 32μ² - ...
        c1 = [-4*L*p**2, 8*L*p**2]                               # μ and μ² in a1 - L
        c2 = [8*B*p**2 + 4*W*p**3, -32*B*p**2 - 24*W*p**3]       # μ and μ² in a2
        for name, x, y in zip(["linear", "quadratic"], c1, c2):
            series[lattice + label, name] = {2: y/16 - x/8}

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
