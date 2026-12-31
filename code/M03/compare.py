"""Compare with Oitmaa, Hamer and Zheng, Series Expansion Methods (2006), Chapter 5.

  energy, moment  Table 5.1, energy per site E0 and staggered magnetization Ms, in powers of λ
  energy1         Eq. (5.14), energy per site of the alternating chain, in powers of λ
  E2, E3, E4      Table 5.3, energy of an open chain of 2, 3 or 4 dimers, in powers of y = λ/8
  w2, w3, w4      Table 5.3, the reduced energies ε2, ε3, ε4 of the same clusters
  dimers, line    Fig. 5.5, energy per site of the uniform chain (λ = 1), summed through λˣ
                  in the dimer and in the Ising expansion
  hop_square      Fig. 5.3(a), square-lattice energies at λ = 1, extrapolated from order 14
  hop_cubic       Fig. 5.3(b), one-magnon energy on the simple cubic lattice at λ = 1
  edge            inset of Fig. 5.3(b), from (π, 0, 0) to (0, π, 0)

In Fig. 5.3(b) x counts the segments of the path from left to right. The curve hop_cubic
is not graded. The book does not say how it continues the series to λ = 1, where the
plain sum misses the zero at k = 0.
"""
import csv
import json
from fractions import Fraction
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {("dimers", "energy1"): result["dimers"]}
for lattice in ("square", "cubic"):
    for quantity in ("energy", "moment"):
        series[lattice, quantity] = result[lattice][quantity]

# One dimer has the energy -3/4 at every λ. A term c λⁿ in the energy is 8ⁿ c yⁿ.
E = {0: np.zeros(8), 1: np.array([-3/4, 0, 0, 0, 0, 0, 0, 0])}
for n in (2, 3, 4):
    E[n] = 8.0**np.arange(8) * result["open chains"][str(n)]
    series["dimers", f"E{n}"] = E[n]
    # n dimers in a row contain two rows of n-1, which share a row of n-2.
    series["dimers", f"w{n}"] = E[n] - 2*E[n-1] + E[n-2]

# One-magnon energy Σ_r t_r cos(k·r), with the series for t_r summed at λ = 1.
r = np.array([shift for shift, _ in result["cubic"]["hopping"]])
t = np.array([sum(coefficients) for _, coefficients in result["cubic"]["hopping"]])
path = np.pi*np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1],
                       [0, 0, 0], [1, 1, 0], [0, 0, 1], [1, 1, 1]])

# Square lattice. Each leg Γ → X → (π/2,π/2) → Γ has unit length.
# Continue (ε² − gap²)/(1 − γ²) to λ = 1. This imposes the zero at Γ.
hops = result["square"]["hopping"]
offsets = np.array([r[:2] for r, _ in hops])
t_even = np.array([c for _, c in hops])  # powers 0, 2, …, 14
gap = t_even.sum(axis=0)
path_sq = np.pi*np.array([[0, 0], [1, 0], [0.5, 0.5], [0, 0]])
fits = {}
for row in reference:
    if row["observable"] != "hop_square":
        continue
    x = float(row["x"])
    k = np.array([np.interp(x, range(4), v) for v in path_sq.T])
    e = np.cos(offsets @ k) @ t_even
    g = 1 - np.cos(k).mean()**2
    if g == 0:
        # The limiting series is 4 times the gap times the k² coefficient.
        d = -0.5 * offsets[:, 0]**2 @ t_even
        regular = 4*np.convolve(gap, d)[:8]
    else:
        regular = np.convolve(e-gap, e+gap)[:8] / g
    table = glc.ida_table(regular.tolist(), at=1, max_degree=3)
    fits[x] = {(a["p_degree"], a["q_degree"], a["r_degree"]): np.sqrt(g*a["value"])
               for a in table["approximants"] if a["status"] == "accepted" and a["value"] > 0}
    row["partial_sum"] = sum(e)

# Use the same full-order differential approximants throughout the path.
families = sorted(set.intersection(*(set(a) for a in fits.values())))
for row in reference:
    if row["observable"] == "hop_square":
        values = [fits[float(row["x"])][key] for key in families]
        mean = np.mean(values)
        row.update(actual=mean, residual=mean-float(row["source"]), status="ungraded",
                   minimum=min(values), maximum=max(values))

for row in reference:
    if row["observable"] == "hop_square":
        continue
    if row["model"] == "square":
        value = Fraction(series["square", row["observable"]][int(row["power"])])
        delta = value - Fraction(row["source"])
        row.update(actual=float(value), residual=float(delta),
                   status="match" if abs(delta) <= Fraction(row["tolerance"]) else "mismatch")
        continue
    if row["observable"] in ("hop_cubic", "edge"):
        x = float(row["x"])
        k = [np.interp(x, range(len(path)), component) for component in path.T]
        calculated = t @ np.cos(r @ k)
    elif row["observable"] in ("dimers", "line"):
        calculated = sum(result[row["observable"]][:int(row["x"]) + 1])
    else:
        calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    if row["observable"] == "hop_cubic":
        status = "ungraded"
    else:
        status = "match" if abs(residual) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=calculated, residual=residual, status=status)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, [*reference[0], "partial_sum", "minimum", "maximum"])
    writer.writeheader()
    writer.writerows(reference)
graded = [row["status"] for row in reference if row["status"] != "ungraded"]
print(graded.count("match"), "of", len(graded), "agree")
