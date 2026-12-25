"""Compare with Zheng, Oitmaa and Hamer, cond-mat/0412184, Tables I and II.

Each table has the series at three momenta, called here
    ordering = (π, π),  axis = (π, 0),  half = (π/2, π/2),
and D, the coefficient of k² for the dispersion and the longitudinal structure
factor, or of q² for the transverse structure factor and the weight, with q = k - Q.
"""
import csv
import json
from fractions import Fraction
import numpy as np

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

for row in reference:
    calculated = Fraction(series[row["model"], row["observable"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=float(calculated), residual=float(residual),
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
