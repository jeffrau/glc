"""Compare the energy per spin and the three Fourier coefficients of the triplet."""
import csv
import json
import math
from fractions import Fraction

from hashlib import sha256

# Check the source inventory before writing any comparisons.
with open("reference.csv", newline="") as f:
    header, *rows = csv.reader(f)
if header != ['equation', 'harmonic', 'power', 'printed', 'tolerance'] or any(len(r) != len(header) or "" in r for r in rows):
    raise ValueError("Incomplete reference.csv")
keys = sorted([[r[i] for i in [0, 1, 2, 4]] for r in rows])
if sha256(json.dumps(keys).encode()).hexdigest() != "34e1773ae454c0b6f7109dd1c4236f3d891911d458039707b3150603d00ed633":
    raise ValueError("Changed reference inventory in reference.csv")

with open("result.json") as f:
    data = json.load(f)
energy = data["series"]["energy_per_site"]["coefficients"]
if data["computed_order"] != 7 or len(energy) != 8 or data["physical_spins_per_cell"] != 4:
    raise ValueError("Expected the seventh-order four-spin calculation")

# In plaquette units, opposite hops form a cosine. The diagonal has four images.
hops = {}
for h in data["hopping"]:
    key = h["a"], h["b"], tuple(h["delta"][:2])
    if key in hops or len(h["coefficients"]) != 8:
        raise ValueError("Duplicate or incomplete hopping series")
    hops[key] = [complex(x, y) for x, y in h["coefficients"]]
factors = {"1": (0, 0, 1), "cos kₓ + cos kᵧ": (1, 0, 2), "cos kₓ cos kᵧ": (1, 1, 4)}

# Check degeneracy and lattice symmetry before using one triplet component.
for x, y, count in factors.values():
    base = hops[0, 0, (x, y)]
    for i in range(3):
        for dx, dy in {(u*s, v*t) for u, v in [(x, y), (y, x)] for s in (-1, 1) for t in (-1, 1)}:
            if not all(abs(z - b.real) <= 2e-13 for z, b in zip(hops[i, i, (dx, dy)], base)):
                raise ValueError("Inconsistent triplet components or equivalent directions")
for (i, j, delta), coefficients in hops.items():
    if i != j or max(map(abs, delta)) > 1:
        if not all(abs(z) <= 2e-13 for z in coefficients):
            raise ValueError("Unexpected mixing or additional harmonic")

with open("comparison.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["eq", "factor", "power", "source", "tolerance", "actual", "residual", "decision"])
    for eq, factor, power, source, tol in rows:
        n = int(power)
        x, y, count = factors[factor]
        value = energy[n] if eq == "6" else count * hops[0, 0, (x, y)][n].real
        diff = value - float(Fraction(source))
        if not math.isfinite(diff):
            raise ValueError("Nonfinite coefficient")
        status = "inside" if abs(diff) <= float(tol) else "outside"
        writer.writerow([eq, factor, n, source, tol, value, diff, status])
        if status == "outside":
            print(eq, factor, n, diff)
