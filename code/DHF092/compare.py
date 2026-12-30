"""J₃ = 0. First positive Dlog Padé pole and residue at Γ, and the single line in Fig. 3.
D6, D7 and D8 use [6/8], [7/7] and [8/6] for d log ω / dx.
"""
import csv
import json
import numpy as np
import glc

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    rows = list(csv.DictReader(f))

# Undo the Zeeman shift once per flavour, only at zero displacement and power zero.
assert data["computed_order"] == 15
for t in data["hopping"]:
    if t["a"] == t["b"] and not any(t["delta"]):
        t["coefficients"][0][0] += .25
result = glc.Result(data)

def energy(path, square=False):
    # 0, 1, 2, 3 denote Γ, (π,0), (π/2,π/2), Γ. Distances are local to a segment.
    leg = min(int(path), 2)
    u = path - leg
    if square and leg:
        u = u**2
    x, y = [(u, 0), (1-u/2, u/2), ((1-u)/2, (1-u)/2)][leg]
    # k in units of π, projected onto (1,1), (-1,1) and divided by 2π.
    q = [(x+y)/2, (y-x)/2]
    block, = result.band_branches([q])
    assert block["known_order"] == 15
    return np.array([b["energy"] for b in block["branches"] for _ in range(b["multiplicity"])])

def dlog(c, m=7):
    return glc.dlog_pade(c.tolist(), m, 14-m)

nodes, weights = np.polynomial.legendre.leggauss(48)

def gap(c, x, m=7):
    # Integrate the logarithmic derivative from 0. Stop at a positive real pole.
    f = dlog(c, m)
    if any(abs(p.imag) < 1e-8 and 0 < p.real <= x for p in f.poles):
        return None
    # Subdivide close to the evaluation point, where a nearby pole steepens the integrand.
    edges = np.r_[x*(1 - 2.**(-np.arange(15))), x]
    half = np.diff(edges)[:, None]/2
    z = edges[:-1, None] + half*(1+nodes)
    poly = np.polynomial.polynomial.polyval
    integral = np.sum(half*weights*poly(z, f.numerator)/poly(z, f.denominator))
    return float(c[0]*np.exp(integral))

def add(row, label, value):
    row[label] = "" if value is None else value
    row[label+"_minus_paper"] = "" if value is None else value - float(row["source"])

gamma = energy(0)[0]
for row in rows:
    if row["panel"] == "Fig3":
        bands = energy(float(row["path"]))
        mean = bands.mean(0)
        for m in (6, 7, 8):
            add(row, f"D{m}", gap(mean, .697, m))
        for i, c in enumerate(bands):
            add(row, f"branch{i+1}", gap(c, .697))
        add(row, "sum15", np.polynomial.polynomial.polyval(.697, mean))
    else:
        for m in (6, 7, 8):
            f = dlog(gamma, m)
            p = min((p for p in f.poles if abs(p.imag) < 1e-8 and p.real > 0), key=lambda p:p.real)
            add(row, f"D{m}", p.real if row["panel"] == "closure" else glc.pade_residue(f, p).real)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
