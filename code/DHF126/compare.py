import math, csv, json
from fractions import Fraction

import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "8505ae2d9643f47163c73b88c2f134e787f930d25c10fa1a1844dd0696c8963d"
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


def basis(nodes):
    out = [[Fraction(1)]]
    for x in nodes[:-1]:
        p = out[-1]
        out.append([a - Fraction(x) * b for a, b in zip([Fraction(0)] + p, p + [Fraction(0)], strict=True)])
    return out

def newton(nodes, values):
    """Newton divided differences, retaining exact ratios of the returned floats."""
    terms = list(map(Fraction, values))
    if len(nodes) < len(terms):
        raise ValueError('Insufficient interpolation nodes')
    for step in range(1, len(terms)):
        for j in range(len(terms) - 1, step - 1, -1):
            terms[j] = (terms[j] - terms[j - 1]) / (Fraction(nodes[j]) - Fraction(nodes[j - step]))
    return terms

def monomials(nodes, values):
    p = newton(nodes, values)
    c = [Fraction(0)] * len(p)
    for row, a in zip(basis(nodes), p):
        for i, v in enumerate(row):
            c[i] += v * a
    return c

def close(x, y, label, tol=2e-13):
    require(math.isfinite(x) and math.isfinite(y) and (abs(x - y) <= tol * (1 + abs(y))), f'{label} differs ({x} versus {y})')

def interpolate(nodes, values):
    require(len(nodes) == len(values) > 0, 'Incomplete polynomial data')
    return monomials(nodes, values)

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

"""Copper nitrate and the bound-triplet neutron intensity.
Eqs. (1)–(2) pp. 2–3, Eq. (4) p. 7, binding and intensity p. 8, appendix pp. 10–11.
"""
import json
from fractions import Fraction
from math import cos, fsum, pi, sin

import glc

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

grid = data["one"]
require(len(grid) == 48, "Three zones")
values, rows = {}, []
for n in range(4):
    line = [4*vector(x, 4, "One-magnon weight")[n] for x in grid]
    A, B = [], []
    for j in range(16):
        k = j*pi/8
        points = [(line[i], i*pi/24) for i in (j, j+16, j+32)]
        a = fsum(x for x, rho in points)/3
        b = 2*fsum(x*sin(rho) for x, rho in points)/3
        close(-2*fsum(x*cos(rho) for x, rho in points)/3, a, "Dimer interference")
        A.append(a)
        B.append(b)
        for v, theta in points:
            pred = a*(1-cos(theta))
            close(v, pred+b*sin(theta), "Sine control")
            rows.append(dict(power=n, kd_pi=j/8, theta_pi=theta/pi, actual=v, eq4=pred, missing=v-pred))
    for m in range(5):
        c = (2 if m else 1)*fsum(v*cos(m*j*pi/8) for j, v in enumerate(A))/16
        b = fsum(v*sin(m*j*pi/8) for j, v in enumerate(B))/8
        if (n, m) != (1, 0) and m <= n:
            values["Eq4", "cos"+str(m), n] = c
        else:
            close(c, 0, "Absent cosine")
        if 1 <= m < n:
            values["Eq4", "sine"+str(m), n] = b
        else:
            close(b, 0, "Other sine")
write_csv("interference.csv", rows)

points = data["first"]
require([v["q"][0] for v in points] == [.45, .475, .5, .525, .55, 1.5], "Wavevectors")
for p, band in zip(points, data["bands"], strict=True):
    q, = p["q"]
    one, = band["branches"]
    close(one["energy"][0], 1, "Dimer gap")
    close(one["energy"][1], -.5*cos(2*pi*q), "Eq. (2)")
    triplet, = [s for s in glc.pairs.PairSpectrum(p).bound_states if s.multiplicity == 3]
    values["bound", "energy "+str(q), 1] = triplet.energy-2
    values["bound", "intensity "+str(q), 2] = 4*triplet.weight("z")
rows = []
for n in (6, 8, 10):
    binding = []
    for size, t, continuum, groups in data["binding"]:
        if size == n:
            triplet, = [g for g in groups if g["multiplicity"] == 3]
            binding.append((t, (continuum[0][0]-triplet["energy"])/t))
    require([t for t, y in binding] == [2**-k for k in range(5, 10)], "Binding sequence")
    for count in (4, 5):
        a, b, *_ = interpolate(*zip(*binding[-count:]))
        rows.append(dict(radius=n, points=count, linear=float(a), quadratic=float(b)))
for row in rows:
    close(row["linear"], a, "Binding convergence", 3e-10)
    close(row["quadratic"], b, "Binding convergence", 3e-8)
write_csv("binding.csv", rows)
values["3pi", "binding", 1] = float(a)
values["3pi", "binding", 2] = float(b)
node = vector(data["node"], 8, "Interference minimum")
for v in node[:4]:
    close(v, 0, "Nominal node through cubic order")
close(4*node[4], sin(3.9*pi)**2/32, "Leading residual at node")
write_csv("node.csv", [dict(order=n, coefficient=4*x, partial_sum=4*fsum(v*.27**j for j, v in enumerate(node[:n+1])))
                       for n, x in enumerate(node)])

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
