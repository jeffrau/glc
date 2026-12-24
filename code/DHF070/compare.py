"""Sensitivity to analysis choices. Differences are estimates minus the paper."""
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "0c1dfb28123cd33cb8551d23940d8b4f2ade302dbd666b72ba5fd2c2aa181012"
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

# Integrate E′/E from the Ising limit to the isotropic model.
x, w = np.polynomial.legendre.leggauss(80)
with open("comparison.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["phase", "method", "L", "M", "paper", "marker_scale", "energy", "difference", "blocking_pole"])
    for row in rows:
        phase = row["phase"]
        case = data[phase]
        assert case["rung"] == float(row["rung"]) and case["cross"] == float(row["cross"])
        a = glc.Series(case["energy"])
        assert a.order == 10
        target = float(row["source"])
        for method, degrees in [("Pade", [4, 5, 6]), ("Dlog", [4, 5])]:
            for l in degrees:
                m = 10 - l - int(method == "Dlog")
                fit = a.pade(l, m) if method == "Pade" else a.dlog_pade(l, m)
                poles = sorted(z.real for z in fit.poles if abs(z.imag) < 1e-9 and 0 < z.real <= 1)
                value = delta = None
                if not poles:
                    if method == "Pade":
                        value = fit.evaluate(1)
                    else:
                        integral = w @ [fit.evaluate(t) for t in (x+1)/2] / 2
                        value = a.coefficients[0] * np.exp(integral)
                    delta = value - target
                out.writerow([phase, method, l, m, target, row["marker_scale"], value, delta,
                              poles[0] if poles else None])
