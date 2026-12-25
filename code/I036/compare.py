"""Compare with Zheng and Oitmaa, Phys. Rev. B 67, 224421 (2003).

Table I: energy per spin E0/NJ, moment M1 of the spin-1/2 sites, and the lower and upper
magnon branches ω⁻/J and ω⁺/J at k = 0, in powers of x.

Table II: both branches on the square lattice as
    ω/J = Σ a_{k,n,m} xᵏ [cos(m k_x) cos(n k_y) + cos(n k_x) cos(m k_y)]/2.
So a_{k,n,m} is the sum of the hopping amplitudes over all displacements (±n, ±m) and
(±m, ±n). The lower branch is a magnon on the spin-1 sites, the upper one on the spin-1/2
sites.

Seven coefficients disagree, all at x¹⁰ on the square lattice. In the lower branch the
harmonics (0,2) and (1,1) differ by 1.0 × 10⁻⁸ and 6.2 × 10⁻⁸, and Table I by their sum. The
cause is not known. The other four differ by 0.5 to 1.4 units in the last digit.

Figs. 1 and 2: energy and M1 against x. The paper evaluates the series with Padé or
differential approximants and does not say which. Here each point is the median of the
[m/n] Padé approximants in x² that use the whole series and have |m-n| ≤ 3, without those
that have a pole for 0 < x ≤ 1. These points are estimates and are not graded.
"""
import csv
import json
from statistics import median
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def pade_median(coefficients, x):
    series = glc.Series(coefficients[::2])  # only even powers of x
    values = []
    for m in range(1, series.order):
        n = series.order - m
        if abs(m - n) <= 3:
            fit = series.pade(m, n)
            if not any(abs(p.imag) < 1e-8 and 0 < p.real <= 1 for p in fit.poles):
                values.append(fit.evaluate(x*x))
    return median(values)

inside = 0
for row in reference:
    data, observable, power = result[row["model"]], row["observable"], int(row["power"])
    if row["x"]:  # a point of Fig. 1 or 2, for example square_energy
        calculated = pade_median(data[observable.split("_")[1]], float(row["x"]))
        inside += float(row["low"]) <= calculated <= float(row["high"])
    elif "(" in observable:  # Table II, for example omega_minus(1,3)
        branch, harmonic = observable.removeprefix("omega_").rstrip(")").split("(")
        n, m = map(int, harmonic.split(","))
        calculated = sum(c[power] for (dx, dy), c in data[branch]
                         if sorted([abs(dx), abs(dy)]) == [n, m])
    else:
        calculated = data[observable][power]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual, status="ungraded")
    if row["tolerance"]:
        row["status"] = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
graded = [row for row in reference if row["tolerance"]]
print(sum(row["status"] == "match" for row in graded), "of", len(graded), "agree")
print(inside, "of", len(reference) - len(graded), "figure points within the reading error")
