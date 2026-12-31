"""Compare with Zheng, Oitmaa and Hamer, Phys. Rev. B 71, 184440 (2005), Tables I and II and Fig. 2.

Each table has the series at three momenta, called here
    ordering = (π, π),  axis = (π, 0),  half = (π/2, π/2),
and D, the coefficient of k² for the dispersion and the longitudinal structure
factor, or of q² for the transverse structure factor and the weight, with q = k - Q.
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

def quadratic(pairs):
    """q² coefficient at Q of S(k) = Σ_r C_r cos(k·r), for q along x: -½ Σ_r x² (-1)^(x+y+z) C_r."""
    r = np.array([r for r, _ in pairs])
    C = np.array([c for _, c in pairs])
    return -(r[:, 0]**2 * (-1.0)**r.sum(axis=1)) @ C / 2

series = {}
for lattice, data in result.items():
    for name, factor in [("dispersion", 1),
                         ("longitudinal", 1),
                         ("transverse", 2),  # The paper sums Sˣ and Sʸ.
                         ("weight", 2)]:
        for momentum, values in zip(["ordering", "axis", "half"], data[name]):
            series[lattice, f"{name}_{momentum}"] = [factor*Fraction(v) for v in values]

    series[lattice, "dispersion_D"] = [c/2 for c in data["curvature"]]
    # In the rotated frame both structure factors are expanded about Q.
    series[lattice, "longitudinal_D"] = quadratic(data["longitudinal pairs"])
    series[lattice, "transverse_D"] = 2*quadratic(data["transverse pairs"])

    # On the line, the weight at order n is Σ_r w_r cos(q r) with r ≤ n < 12.
    harmonics = np.fft.rfft(data["weight line"], axis=0).real / 12
    r = np.arange(len(harmonics))
    series[lattice, "weight_D"] = 2 * (-(r**2) @ harmonics / 2)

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

# Eqs. (28)–(30). Use all positive, nonsingular fits for each scalar.
# The coefficient of k² in ε² is 2CD. At Γ, ε²/(1−λ²) tends to c².
def continue_scalar(a):
    rows = glc.ida_table(a.tolist(), at=1, max_degree=3)["approximants"]
    return np.array([v["value"] for v in rows if v["status"] == "accepted" and v["value"] > 0])

d = np.array(result["square"]["curvature"][::2]) / 2
v2 = continue_scalar(2*np.convolve(gap, d)[:8])
amplitude2 = continue_scalar(np.cumsum(np.convolve(gap, gap)[:8]))
estimates = {"zone_axis": [fits[1][key] for key in families],
             "zone_half": [fits[2][key] for key in families],
             "speed_squared": v2, "speed": np.sqrt(v2), "gap_amplitude": np.sqrt(amplitude2)}

for row in reference:
    if row["observable"] == "hop_square":
        continue
    if row["observable"] in estimates:
        values = estimates[row["observable"]]
        row.update(actual=np.mean(values), residual=np.mean(values)-float(row["source"]),
                   status="ungraded", minimum=min(values), maximum=max(values))
        continue
    calculated = Fraction(series[row["model"], row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=float(calculated), residual=float(residual),
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, [*reference[0], "partial_sum", "minimum", "maximum"])
    writer.writeheader()
    writer.writerows(reference)
graded = [row for row in reference if row["status"] != "ungraded"]
print(sum(row["status"] == "match" for row in graded), "of", len(graded), "agree")
