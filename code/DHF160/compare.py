from fractions import Fraction
from hashlib import sha256
from math import cos
from math import fsum
from math import pi
import csv
import glc
import json
import math

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "8c7657264e0b1c1c0b55a7deebb92fbdbfcf7d6c08bff81b3dbbc8bc56b39e19"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def read_csv(filename):
    with open(filename, encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def vector(terms, order, label):
    require(len(terms) == order + 1 and all(map(math.isfinite, terms)), f'{label} requires finite coefficients through order {order}')
    return terms

def write_csv(filename, rows):
    with open(filename, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

"""Frustrated rung ladder and the two-triplet threshold.
Eqs. (1)–(8), (22)–(25) and following bound and continuum energies, pp. 2 and 5, Figs. 3–4.
"""

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

values, table, curves, slope = {}, [], {}, {}
delta = [1/128, 1/256, 1/512]
rays = [(1, 0), (0, 1), (1, 1), (.5, .25)]+[(1, z) for d in delta for z in (-d, d)]
for (x, y, e, bands, pairs), ray in zip(data, rays, strict=True):
    require((x, y) == ray and [p["q"] for p in bands] == [[i/16] for i in range(9)], "Leg grid")
    z = [vector(r["branches"][0]["energy"], 2, "Triplet") for r in bands]
    for i, (u, v, w) in enumerate(z):
        close(u, 1, "Bare gap")
        k = pi*i/8
        close(v, x*cos(k)+y*cos(2*k), "First-order harmonic")
        hops = x*x+y*y-v*v/2
        close(w, hops, "Two-hop control")
        table.append(dict(j1=x, j2=y, q=i/16, actual=w, printed=.75*(x*x+y*y), two_hop=hops))
    curves[ray] = z
    if pairs:
        point, = pairs
        require(point["q"] == [.5] and not point["cutoff_limited"], "Momentum or cutoff")
        raw, = point["shells"][0]["poles"]
        require(raw["cutoff_error"] < 1e-10, "Pole convergence")
        pole, = glc.pairs.PairBoundSeries(point).bound_states
        require(pole.multiplicity == 3, "Spin one")
        u, v, w = vector(pole.energy.coefficients, 2, "Pole")
        close(u, 2, "Pair cost")
        slope[y] = v
        if y == 0:
            values["pi", "bound", 1], values["pi", "bound", 2] = v, w
            values["pi", "edge", 2] = min(a[2]+b[2] for a, b in zip(z, reversed(z)))
            values["pi", "vacuum norm", 2] = -vector(e, 2, "Vacuum")[2]/2
            require(point["probes"] == ["half", "full"], "Probe names")
            half = pole.weight("half").coefficients
            full = pole.weight("full").coefficients
            for n in (0, 1):
                close(half[n], 0, "Leading weight")
            weight = 2*half[2]
            close(2*full[2], 4*weight, "Full rung control")
            values["pi", "weight", 2] = weight
derivative = [(slope[d]-slope[-d])/(2*d) for d in delta]
for factor in (4, 16):
    derivative = [(factor*b-a)/(factor-1) for a, b in zip(derivative, derivative[1:])]
values["pi", "delta2", 1], = derivative

def harmonic(ray, k, n):
    u = curves[ray]
    return fsum(u[i][n]*cos(k*pi*i/8)*(1 if i in (0, 8) else 2) for i in range(9))/(8 if k else 16)

for name, k, ray in [("a1", 1, (1, 0)), ("a2", 2, (0, 1))]:
    values[name, "cos"+str(k), 1] = harmonic(ray, k, 1)
    values[name, "cos0", 2] = harmonic(ray, 0, 2)
    values[name, "cos"+str(2*k), 2] = harmonic(ray, 2*k, 2)
for k in (1, 3):
    values["mixed", "cos"+str(k), 2] = harmonic((1, 1), k, 2)-harmonic((1, 0), k, 2)-harmonic((0, 1), k, 2)
write_csv("bands.csv", table)

references = read_csv("reference.csv")
assert len(references)

comparisons = []
for row in references:
    actual = values[row["model"], row["observable"], int(row["power"])]
    source = float(Fraction(row["source"]))
    residual = actual - source
    tolerance = float(row["tolerance"])
    status = "match" if abs(residual) <= tolerance else "mismatch"
    comparisons.append(dict(row, actual=actual, residual=residual, status=status))

write_csv("comparison.csv", comparisons)
