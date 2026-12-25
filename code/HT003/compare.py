"""Compare with Seifert and Drumheller, Phys. Rev. B 18, 3703 (1978), Sec. III and Table I.

With X = S(S + 1), z = 4 neighbours, J = 1 and β = 1/kT, the paper defines
    (3/2zX²) C/β² = Σ c_nm βⁿ D^m      (4)   C is the heat capacity per spin over k
    (3/X) χ/β = 1/(Σ b_nm βⁿ D^m)      (3b)  χ is per spin, without g²μ_B²
In reference.csv "C2" and "C4" are c_n2 and c_n4, "z2" is b_n2 for the field along D and "x2"
is b_n2 for the field perpendicular to D. The values are the formulas of Sec. III for
S = 1/2, 1 and 3/2, with the lattice constants p1 = p3 = 0, p2 = 2 and the parameters s2, q2,
l1 and l2 of each pattern from Table I. The model name is S_pattern.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def inverse(a):
    """Power series 1/a."""
    b = [1/a[0]]
    for n in range(1, len(a)):
        b.append(-sum(a[j]*b[n-j] for j in range(1, n+1)) / a[0])
    return b

z = 4
D = np.array([0, 1, 2])
series = {}
for name in dict.fromkeys(row["model"] for row in reference):
    S = float(name.split("_")[0])
    X = S*(S + 1)
    runs = [result[f"{name}_{d}"] for d in D]
    c = [[3/(2*z*X**2) * v for v in run["C"][2:]] for run in runs]
    b_z = [inverse([3/X * v for v in run["z"][1:]]) for run in runs]
    b_x = [inverse([3/X * v for v in run["x"][1:]]) for run in runs]
    for quantity, values in [("C", c), ("z", b_z), ("x", b_x)]:
        # Solve for the coefficients of D⁰, D² and D⁴ at each power of β.
        _, series[name, quantity+"2"], series[name, quantity+"4"] = np.linalg.solve(
            np.stack([D**0, D**2, D**4], axis=1), values)

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
