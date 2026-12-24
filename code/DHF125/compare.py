import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "04fa9d09ad626f4c092f9601206e9a979a3ce1961d7d1f1443740b85ffae5f3c"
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

from fractions import Fraction
import math
import numpy as np

with open("result.json", encoding="utf-8") as stream:
    data = json.load(stream)

def energy(result, unit="cell"):
    return result["series"]["energy_per_" + unit]["coefficients"]

def real(term):
    vals = np.array(term["coefficients"])
    if np.max(np.abs(vals[:, 1])) > 1e-12:
        raise ValueError("Expected real amplitudes")
    return vals[:, 0]

def hopping(result, n, delta=(0,), a=0, b=0):
    hops = result["hopping"] if isinstance(result, dict) else result
    vector = tuple(delta) + (0,) * (3-len(delta))
    return sum(real(h)[n] for h in hops
               if (h["a"], h["b"], tuple(h["delta"])) == (a, b, vector))

def fit(matrix, samples):
    terms, _, rank, _ = np.linalg.lstsq(matrix, samples, rcond=None)
    if rank != len(matrix[0]) or np.max(np.abs(matrix @ terms - samples)) > 1e-11:
        raise ValueError("Insufficient or inconsistent coupling directions")
    return terms

r = data["chain"]
# Fit the second-order amplitude after removing the square of the first order.
grid, values = [], []
for j in range(1, 17):
    k = math.pi*j/8
    z = r["series"][f"one_particle_weight_q{j}_probe0"]["coefficients"]
    grid.append([1, math.cos(k), math.cos(2*k), math.sin(k)/math.tan(k/4)])
    values.append((z[2]/z[0] - (z[1]/z[0])**2/4)/2)
amplitudes = dict(zip(("constant", "cos1", "cos2", "sine"), fit(grid, values)))

def coefficient(model, term, n):
    if model == "Eq30":
        return energy(r, "site")[n]
    if model == "Eq34":
        return (2 if int(term[-1]) else 1)*hopping(r, n, [int(term[-1])])
    if model in ("Eq36", "Eq37"):
        hops = [h for h in r["hopping"] if h["a"] == h["b"] == 0]
        gap = sum(real(h) for h in hops)
        inverse = -sum(real(h)*h["delta"][0]**2 for h in hops)
        if model == "Eq36":
            return .5/inverse[1] if n == 0 else -.5*inverse[2]/inverse[1]**2
        return np.convolve(gap, inverse)[n]
    if model == "Eq75":
        if n == 2:
            return amplitudes[term]
        forward = r["series"]["one_particle_weight_q16_probe0"]["coefficients"]
        return 2*forward[0] if n == 0 else forward[1]/(2*forward[0])
    kind, momentum = term.split()
    pair = next(p for p in data["pairs"][-1] if p["q"] == [float(momentum)])
    s, t = pair["response"]["groups"][:2]
    if (s["multiplicity"], t["multiplicity"]) != (1, 3):
        raise ValueError("Unexpected spin sectors")
    return {"singlet":s["energy"]-2, "triplet":t["energy"]-2, "edge":pair["continuum"][0][0]-2,
            "weight":2*t["tensor"][0][0][0]}[kind]

with open("reference.csv", newline="", encoding="utf-8") as stream:
    references = list(csv.DictReader(stream))

with open("comparison.csv", "w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, [*references[0], "actual", "residual", "status"])
    writer.writeheader()
    for ref in references:
        actual = float(coefficient(ref["model"], ref["observable"], int(ref["power"])))
        delta = actual - float(Fraction(ref["source"]))
        if not math.isfinite(delta):
            raise ValueError("Nonfinite reading")
        status = "match" if abs(delta) <= float(ref["tolerance"]) else "mismatch"
        writer.writerow(dict(ref, actual=actual, residual=delta, status=status))
