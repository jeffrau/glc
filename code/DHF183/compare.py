"""Recover linked contributions from the open chains and compare at fixed order."""
import csv
import json
from fractions import Fraction
from math import cos, isclose, pi, sin

with open("result.json") as f:
    raw = json.load(f)

def check(x, y):
    if not isclose(x, y, rel_tol=0, abs_tol=2e-12):
        raise ValueError(f"Inconsistent segment or symmetry: {x}, {y}")

segments = {(r["n"], r["field"]): r for r in raw["ladder"]}
if len(segments) != len(raw["ladder"]) or len(segments) != 6:
    raise ValueError("Expected six distinct open chains")

# The edge and field shifts cancel in the four-triplet denominator.
spinon = segments[4, 1.2]["energy"][2]
for h in (1.2, 1.3):
    r = segments[4, h]
    check(r["energy"][0], r["edge"]/2 - 1.5 - 2*h)
    check(r["energy"][2], spinon)

# One nearest-neighbor transfer and the vacuum correction per link.
g = segments[2, 0.4]["energy"][2]
left, right = sorted(segments[2, 0.4]["modes"])
linear = right[1] - left[1]
# Restore both subtracted vacuum links. The symmetric mode has half its
# weight on the ends, the antisymmetric mode has all its weight there.
even, odd, partner = sorted(segments[3, 0.4]["modes"])
symmetric = 2*(even[2] + 2*g)
antisymmetric = odd[2] + 2*g
a = (symmetric + antisymmetric)/2
b = (symmetric - antisymmetric)/2
# Check both coefficients against all open-chain levels, including four rungs.
for n, h in ((2, 0.4), (3, 0.4), (3, 0.52), (4, 0.4)):
    r = segments[n, h]
    check(r["energy"][2], (n-1)*g)
    for j, mode in zip(range(1, n+1), sorted(r["modes"]), strict=True):
        q = j*pi/(n+1)
        v = [(2/(n+1))**0.5*sin(i*q) for i in range(1, n+1)]
        check(mode[0], 1-h)
        check(mode[1], -linear*cos(q))
        predicted = 2*b*sum(x*y for x, y in zip(v, v[2:]))
        for i, x in enumerate(v):
            paths = (i > 1) + (i < n-2)
            blocked = paths + (i > 0) + (i < n-1)
            predicted += x*x*(paths*a - blocked*g)
        check(mode[2], predicted)

up, down = raw["moments"]
for u, d in zip(up, down, strict=True):
    check(u, -d)
values = {
    ("J=5/8", "spinon_C", 2): spinon,
    ("J=5/8", "spinon_C_decimal", 2): spinon,
    ("J=5/8", "inverse_magnon_mass", 1): linear,
    ("J=5/8", "inverse_magnon_mass", 2): -8*b,
    ("J=5/8", "magnon_condensation_field", 2): 2*(a+b) - 4*g,
    ("J=5/8", "vacuum_energy_per_rung", 2): g,
    ("XXZ", "staggered_amplitude", 2): (up[2]-down[2])/(up[0]-down[0]),
}
with open("reference.csv", newline="") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    actual = values.pop((r["model"], r["observable"], int(r["power"])))
    delta = actual - float(Fraction(r["source"]))
    status = "match" if abs(delta) <= float(r["tolerance"]) else "mismatch"
    r.update(actual=actual, residual=delta, status=status)
if values:
    raise ValueError(f"Missing references for {list(values)}")
with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
