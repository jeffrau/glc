import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "21ec1ca5ca23a603df9449fbad1b0a287cfc8dfaee84eba218ee17ddf6dd4994"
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

# Reconstruct the Fourier coefficients on both meshes before fitting in frustration.
def coefficient(model, term, n):
    kind, power, mode = term.split("_")
    h = int(mode[3:])
    points, values = [], []
    for grid, size in enumerate([12, 16]):
        for j, alpha in enumerate([0, .25, .5]):
            r = data[f"residue{grid}_{j}"]
            if kind == "pole":
                weights = [4*r["series"][f"one_particle_weight_q{i}_probe0"]["coefficients"][n]
                           for i in range(size)]
                value = np.fft.rfft(weights)[h].real / size
            else:
                value = hopping(r, n, [h//2])
            points.append([1, alpha])
            values.append((2 if h else 1)*value)
    return fit(points, values)[int(power[1:])]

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
