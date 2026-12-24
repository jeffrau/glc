import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "fe0662618e949a10bdf24f4619470b6cb9a81de9a413e2b561d4921296fbc1e8"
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

def coefficient(model, term, n):
    j = int(term.split("^")[-1])
    grid, values = [], []
    for x, y, e, r in data["samples"]:
        if model == "E":
            value = e[n]/4
        else:
            if r["computed_order"] < n:
                continue
            u, v = map(int, model[1:])
            # Eq. B1 uses half the ordinary (3,1) product of cosines.
            factor = 8 if (u, v) == (3, 1) else 2**((u != 0) + (v != 0))
            value = factor*hopping(r, n, [u, v])
            if n == 5:
                if not j and (x, y) == (1, 0):
                    return value
                continue
        grid.append([x**(n-i)*y**i for i in range(n+1)])
        values.append(value)
    return fit(grid, values)[j]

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
