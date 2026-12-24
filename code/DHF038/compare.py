"""Sensitivity to analysis choices. Differences are estimates minus the paper."""
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "bcd89adea6226bb71536c8a17988981a23818db0954efcc220872ae3f0a2dd8a"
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

import glc
import numpy as np

with open("result.json") as f:
    data = json.load(f)

# A biased power turns the critical singularity into a simple pole.
def first_pole(series, degrees):
    for l, m in degrees:
        fit = series.pade(l, m)
        roots = [z.real for z in fit.poles if z.real > 0 and abs(z.imag) < 1e-9]
        if roots:
            return f"{l}/{m}", min(roots)
    return "", None

crossing = []
with open("comparison.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["observable", "J_over_Jprime", "paper", "half_stroke", "fit", "lambda", "difference"])
    for row in rows:
        name = row["observable"]
        x, y = float(row["ratio"]), float(row["source"])
        a = glc.Series(data[name][str(x)])
        if name == "gap":
            assert a.order == 5
            # Solid curve. Use [4/1] only if [3/2] has no positive pole.
            trials = [[(3, 2), (4, 1)]]
            bias = -1/0.71
        else:
            assert a.order == 4
            trials = [[(2, 2)], [(1, 3)], [(3, 1)]]
            bias = 1/1.4
        for degrees in trials:
            fit, pole = first_pole(a.power(bias), degrees)
            label = fit or "/".join(map(str, degrees[0])) + " no pole"
            out.writerow([name, x, y, row["half_stroke"], label, pole,
                          pole-y if pole is not None else None])
            if name == "susceptibility" and fit == "2/2":
                crossing.append((x, y, pole))
ratios, paper, calculated = np.array(sorted(crossing)).T
for label, line in [("paper", paper), ("[2/2]", calculated)]:
    assert np.all(np.diff(line) > 0) and line[0] < 1 < line[-1]
    print(label, "α at λ = 1", 1/np.interp(1, line, ratios))
