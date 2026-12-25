"""Compare with Zheng, Hamer and Oitmaa, Phys. Rev. B 60, 6608 (1999).

Tables are numbered as in the preprint, arXiv:cond-mat/9811030. The journal prints only the
susceptibility part of Table III.

Table II   E0/(NJ) and staggered magnetization M per spin, in powers of λ. orthogonal_x_0 to
           orthogonal_x_3 have x = 0.7, 0.8, 1 and 2.
Table III  integers c_{k,l} of order n in x, Eqs. (15) and (16) with Z0 = 1 + 3exp(-β). Per spin
               Tχ and ln Z = Σ_n (x/12)ⁿ/(12 n!) Σ_{k,l} c_{k,l} βᵏ Z0^(-l).
           For ln Z this is the sum over n ≥ 1, and the first integers have n = 2. The other
           part of Eq. (15), 3β/4 + ln Z0, is the value per dimer and is not compared. The
           listed power is n. For small n the series in β fix every integer (k*_l*). For larger
           n the coefficients of βᵐ xⁿ are compared (beta*).
Table I    a_{k,n,m} in the triplet energy Σ a_{k,n,m} xᵏ cos(m kx + n ky), listed as cos_n_m
           under the power k.
"""
import csv
import json
from fractions import Fraction
from math import factorial
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

calculated = {}

# Table II.
for i, x in enumerate(["0.7", "0.8", "1", "2"]):
    for observable, name in [("energy", "energy"), ("observable", "M")]:
        for k, value in enumerate(result["neel"][x][name]):
            calculated[f"orthogonal_x_{i}", observable, k] = value

# Table III. First 1/Z0^l in powers of β, by repeated division by Z0.
Z0 = [Fraction(4)] + [Fraction(3*(-1)**j, factorial(j)) for j in range(1, 11)]
inverse = [[Fraction(1)] + [Fraction(0)]*10]
for l in range(7):
    series = []
    for m in range(11):
        series.append((inverse[l][m] - sum(Z0[j]*series[m-j] for j in range(1, m+1)))/Z0[0])
    inverse.append(series)

def polynomial(values):
    """Exact coefficients of the polynomial with the given values at x = 0, 1, 2, ..."""
    total = [0]*len(values)
    for i, value in enumerate(values):
        basis = [value]  # becomes the value at x = i and zero at the other points
        for j in range(len(values)):
            if j != i:
                basis = [(low - j*high)/(i - j) for low, high in zip([0] + basis, basis + [0])]
        total = [t + b for t, b in zip(total, basis)]
    return total

table = {}
with open("table-III.csv") as f:
    for row in csv.DictReader(f):
        integers = table.setdefault((row["observable"], int(row["n"])), {})
        integers[int(row["k"]), int(row["l"])] = int(row["integer"])

runs = [result["thermal"][str(x)] for x in range(11)]
agree = []
for quantity, name, shift in [("log_partition", "ln Z", 0), ("susceptibility", "chi", 1)]:
    # Tχ has one power of β less than χ.
    powers = range(len(runs[0][name]) - shift)
    in_x = [polynomial([Fraction(run[name][m + shift]) for run in runs]) for m in powers]
    for n in range(7):
        if (quantity, n) not in table:
            continue
        integers = table[quantity, n]
        prefactor = Fraction(1, 12*factorial(n)*12**n)
        weights = [[inverse[l][m-k] if m >= k else 0 for k, l in integers] for m in powers]
        for m in powers:
            printed = prefactor*sum(w*c for w, c in zip(weights[m], integers.values()))
            agree.append(in_x[m][n] == printed)
            calculated["orthogonal_dimers", f"{quantity}_beta{m}", n] = in_x[m][n]
        # Solve for the listed integers if there are enough powers of β. The table leaves out
        # those that are zero.
        solution, _, rank, _ = np.linalg.lstsq(np.array(weights, float),
                                               [float(in_x[m][n]/prefactor) for m in powers])
        if rank == len(integers):
            for (k, l), c in zip(integers, solution):
                calculated["orthogonal_dimers", f"{quantity}_k{k}_l{l}", n] = round(c)
print("Table III gives", sum(agree), "of", len(agree), "coefficients of xⁿβᵐ exactly")

# Table I. The hops by (m, n) and (-m, -n) are equal and make one cosine.
hops = {(m, n): t for m, n, t in result["triplet"]["hopping"]}
for (m, n), t in hops.items():
    for k, value in enumerate(t):
        calculated["orthogonal_dimers", f"cos_{n}_{m}", k] = value if m == n == 0 else 2*value

for row in reference:
    value = calculated[row["model"], row["observable"], int(row["power"])]
    residual = value - Fraction(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# Table I as a dispersion. The printed sum has one band, but there are two, because a cell holds
# a horizontal and a vertical dimer. Even n + m keeps the orientation and odd n + m changes it.
kx, ky = 2*np.pi*np.array(result["triplet"]["momenta"]).T
lower, upper = [np.array([bands[i] for bands in result["triplet"]["bands"]]) for i in (0, -1)]
horizontal, vertical, mixing, allowed = np.zeros((4, *lower.shape))  # [momentum, power]
with open("table-I.csv") as f:
    for row in csv.DictReader(f):
        k, n, m, coefficient = int(row["power"]), int(row["n"]), int(row["m"]), row["source"]
        if k > 10:
            continue
        a = float(coefficient)
        # Allow half a unit of the last printed digit for each term, and rounding errors.
        digits = coefficient.split("e")[0].split(".")[1]
        unit = 10.0**(int((coefficient + "e0").split("e")[1]) - len(digits))
        allowed[:, k] += unit/2 + 2e-13
        if (n + m) % 2:
            mixing[:, k] += a*np.cos(m*kx + n*ky)
        else:
            horizontal[:, k] += a*np.cos(m*kx + n*ky)
            vertical[:, k] += a*np.cos(m*ky - n*kx)  # turned by 90 degrees
one_band = horizontal + mixing
mean, split = (horizontal + vertical)/2, np.hypot((horizontal - vertical)/2, mixing)

def same(x, y):
    return abs(x - y) <= allowed

print("Momenta tested:", len(kx))
print("Through x⁹ both bands equal the printed sum at",
      sum((same(lower, one_band) & same(upper, one_band))[:, :10].all(axis=1)))
print("At x¹⁰ the printed sum is one of the two bands at",
      sum((same(lower, one_band) | same(upper, one_band))[:, 10]))
print("At x¹⁰ Table I with both orientations and their mixing gives both bands at",
      sum((same(lower, mean - split) & same(upper, mean + split))[:, 10]))
