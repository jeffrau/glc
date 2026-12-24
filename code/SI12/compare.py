import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "97e7aff34be4054bf1c31e354f9afcb0c3d940ad6346c44b9629ebf3f3e16b38"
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

def key(row):
    return (row['model'], row['observable'], int(row['power']))

import csv, json

with open("result.json") as f:
    data = json.load(f)
with open("reference.csv") as f:
    targets = list(csv.DictReader(f))

from fractions import Fraction
import numpy as np
def thermal_coefficients(samples):
    # Fit each cell sum separately. At power n, every connected contribution
    # fits on n+1 sites, even when two local field derivatives are taken.
    def fit(radius, rows):
        x = np.array([row[0] for row in rows])
        y = np.array([row[1:] for row in rows])
        shape = y.shape
        flat = y.reshape(len(x), -1)
        mean = flat.mean(axis=0)
        matrix = np.polynomial.chebyshev.chebvander(x/radius, len(x)-1)
        c = np.linalg.solve(matrix, flat-mean)
        c[0] += mean
        for u, *check in samples[-1][1]:
            err = np.polynomial.chebyshev.chebval(u/radius, c) - np.ravel(check)
            assert np.max(np.abs(err)) < 1e-8
        degree = len(x)-1
        basis = np.eye(len(x))
        transform = np.array([np.pad(np.polynomial.chebyshev.cheb2poly(row), (0, degree-n))
                              for n, row in enumerate(basis)]).T
        powers = (transform @ c).reshape(shape)
        precision = shape[2]
        for n in range(precision):
            powers[n] /= radius**n
            assert np.max(np.abs(powers[n,:,n:] - powers[n,:,n:n+1])) < 2e-7
        return np.array([powers[n, :, n] for n in range(precision)])
    a, b = [fit(radius, rows) for radius, rows in samples[:2]]
    assert np.max(np.abs(a-b) / np.maximum(1, np.abs(b))) < 2e-7
    return b

values = {}
for e, (energy, points) in data["particles"].items():
    for p, v in enumerate(energy):
        values[e,"energy",p] = v
    # Use the unperturbed energy to select the same branch at every k.
    labels = ["minus","plus"] if float(e) else ["doublet"]
    bands = [sorted(r["branches"], key=lambda s: s["energy"][0]) for r in points]
    assert all(len(b)==len(labels) and sum(s["multiplicity"] for s in b)==2 for b in bands)
    wave = 2*np.pi*np.array([point["q"][0] for point in points])
    for j, label in enumerate(labels):
        for p in range(4):
            y = np.array([b[j]["energy"][p] for b in bands])
            X = np.cos(wave[:,None] * np.arange(p+1))
            for omit in range(len(y)):
                keep = np.arange(len(y)) != omit
                a, _, rank, _ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
                assert rank == p+1 and abs(X[omit] @ a - y[omit]) < 2e-12
            for l, v in enumerate(np.linalg.lstsq(X, y, rcond=None)[0]):
                values[e, label+"_"+str(l), p] = v

for a, energy in data["heat"].items():
    for p in [2, 3]:
        values["a"+a, "high", p] = -(p-1)*energy[p-1]
for n, v in enumerate(data["zero"]):
    values["0","zero",n] = v

for e, samples in data["thermal"].items():
    series = thermal_coefficients(samples)
    for j in range(4,81):
        tau = j/40
        coeffs = series[:,:,j-4].copy()
        coeffs[:,0] *= -tau  # f = −T log Z per spin
        for k, obs in enumerate(["free","heat","x","y","z"]):
            for n, value in enumerate(coeffs[:,k]):
                values[e+"@"+str(tau),obs,n] = value
        for alpha in ([5,-5,-7.5,-10] if e=="0" else [-7.5]):
            model = e+"@"+str(alpha)
            values[model,"sumheat",3,tau] = np.polynomial.polynomial.polyval(1/alpha, coeffs[:,1])
            if alpha == -7.5 and e=="0":
                for name, k in [("sumx",2),("sumz",4)]:
                    values[model,name,2,tau] = np.polynomial.polynomial.polyval(1/alpha, coeffs[:3,k])

results = []
for row in targets:
    key = row["model"], row["observable"], int(row["power"])
    if row["x"]:
        key += (float(row["x"]),)
    actual = float(values[key])
    delta = actual - float(Fraction(row["source"]))
    status = "match" if abs(delta) <= float(row["tolerance"]) else "mismatch"
    results.append(dict(row, actual=actual, residual=delta, status=status))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)
